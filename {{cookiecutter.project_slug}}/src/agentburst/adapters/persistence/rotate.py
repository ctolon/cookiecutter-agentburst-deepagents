"""Encrypts everything that is stored again with the current key, while the application goes on working.

It can be stopped and started again: what has the current key already is left alone.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine

from agentburst.adapters.files import TEMPORARY, write_file
from agentburst.adapters.persistence.agent_folder import SEALED, AgentFolder
from agentburst.adapters.persistence.crypto import Cipher
from agentburst.adapters.persistence.checkpoint_folder import renewed
from agentburst.adapters.persistence.checkpoints import STATE_FILE, renew
from agentburst.adapters.persistence.dialect import beside, is_sqlite, make_engine
from agentburst.adapters.persistence.tables import metadata
#% if cookiecutter.rag
from agentburst.adapters.persistence.tables import artifacts, files
#% endif
from agentburst.config.settings import Settings
#% if cookiecutter.rag
from agentburst.domain.errors import NotFound
#% endif

BATCH = 200


async def rotate(s: Settings, engine: AsyncEngine, cipher: Cipher, storage: Any = None) -> AsyncIterator[tuple[str, int]]:
    """Yields the name of every place and how many values were encrypted again there."""
    if not cipher.name:
        raise ValueError("security.encryption_key is not set")
    for table in metadata.sorted_tables:
        for column in (c for c in table.c if c.info.get("encrypted")):
            yield f"{table.name}.{column.name}", await _column(engine, cipher, table, column)
        for column in (c for c in table.c if c.info.get("sealed")):  # JSON, or one encrypted text in its place
            yield f"{table.name}.{column.name}", await _column(engine, cipher, table, column, quoted=True)
    #% if cookiecutter.rag
    if storage:
        yield "uploaded files", await _uploads(engine, storage)
    #% endif
    root = Path(s.persistence.path)
    if s.persistence.encrypt_files:
        yield "files of agents", await asyncio.to_thread(_files, root / "agents", _agent_file(cipher))
    if s.persistence.checkpoints == "filesystem":
        yield "steps of conversations", await asyncio.to_thread(_files, root / "checkpoints", lambda _, data: renewed(data, cipher))
    async for name, done in _langgraph(s.database.url.get_secret_value(), cipher):
        yield name, done
    if (own := root / STATE_FILE).exists():
        async for name, done in _langgraph(f"sqlite:///{own}", cipher, own=True):
            yield f"{name} in {STATE_FILE}", done


async def _column(engine: AsyncEngine, cipher: Cipher, table: sa.Table, column: sa.Column[Any], quoted: bool = False) -> int:
    done, last, id_ = 0, None, table.c.id
    stored: Any = sa.cast(column, sa.Text) if quoted else column
    old = sa.and_(stored.like('"e:%'), stored.not_like(f'"e:{cipher.name}:%')) if quoted else sa.and_(column.is_not(None), column.not_like(f"e:{cipher.name}:%"))
    while True:
        query = sa.select(id_, stored).where(old).order_by(id_).limit(BATCH)
        async with engine.connect() as c:
            rows = (await c.execute(query if last is None else query.where(id_ > last))).all()
        if not rows:
            return done
        async with engine.begin() as c:
            for id, value in rows:
                # Only if nobody has written it in the meantime; what is written now has the new key anyway.
                change = sa.update(table).where(id_ == id, stored == value).values({column.name: cipher.encrypt(cipher.decrypt(json.loads(value) if quoted else value))})
                done += (await c.execute(change)).rowcount
        last = rows[-1][0]


#% if cookiecutter.rag
async def _uploads(engine: AsyncEngine, storage: Any) -> int:
    done = 0
    async with engine.connect() as c:
        # as `storage_key` in domain/models.py
        keys = [f"{folder}/{id}" for folder, table in (("files", files), ("artifacts", artifacts)) for id in (await c.execute(sa.select(table.c.id))).scalars()]
    for key in keys:
        try:
            done += await storage.renew(key)
        except NotFound:  # deleted in the meantime, or its upload never ended
            continue
    return done


#% endif
def _files(root: Path, again: Callable[[Path, bytes], bytes | None]) -> int:
    done = 0
    for file in root.rglob("*"):
        if file.is_file() and not file.name.startswith(TEMPORARY) and (new := again(file, file.read_bytes())) is not None:
            write_file(file, new)
            done += 1
    return done


def _agent_file(cipher: Cipher) -> Callable[[Path, bytes], bytes | None]:
    folder = AgentFolder(Path(), cipher)

    def again(_: Path, data: bytes) -> bytes | None:
        current = data.startswith(SEALED) and data.partition(b"\n")[2].startswith(f"e:{cipher.name}:".encode())
        return None if current else folder.sealed(folder.opened(data))

    return again


async def _langgraph(url: str, cipher: Cipher, own: bool = False) -> AsyncIterator[tuple[str, int]]:
    """The tables that LangGraph made: the type of a value names the key."""
    lite = is_sqlite(url)
    place = beside(url) if lite and not own else url
    if lite and not await asyncio.to_thread(Path(place.removeprefix("sqlite:///")).exists):
        return  # the steps are somewhere else
    engine = make_engine(place, 1)
    step = ["thread_id", "checkpoint_ns", "checkpoint_id"]
    places = (
        [("checkpoints", step, "checkpoint"), ("writes", [*step, "task_id", "idx"], "value")]
        if lite
        else [("checkpoint_blobs", [*step[:2], "channel", "version"], "blob"), ("checkpoint_writes", [*step, "task_id", "idx"], "blob")]
    )
    try:
        for name, key, content in places:
            table = sa.table(name, *(sa.column(k) for k in key), sa.column("type", sa.Text), sa.column(content, sa.LargeBinary))
            kind, value = table.c.type, table.c[content]
            query = sa.select(table).where(kind.not_like(f"%+{cipher.name}"), kind != "empty", value.is_not(None)).limit(BATCH)
            done = 0
            while rows := await _all(engine, query):
                async with engine.begin() as c:
                    for r in rows:
                        new_kind, new = renew(r["type"], bytes(r[content]), cipher)
                        change = sa.update(table).where(*(table.c[k] == r[k] for k in key), kind == r["type"]).values({"type": new_kind, content: new})
                        done += (await c.execute(change)).rowcount
            yield name, done
        table = sa.table("store", sa.column("prefix"), sa.column("key"), sa.column("value", sa.JSON().with_variant(JSONB(), "postgresql")))
        sealed, done, last = table.c.value["sealed"].as_string(), 0, ("", "")
        place = sa.tuple_(table.c.prefix, table.c.key)
        old = sa.select(table.c.prefix, table.c.key, sealed.label("sealed")).where(sealed.not_like(f"e:{cipher.name}:%")).order_by(table.c.prefix, table.c.key)
        while rows := await _all(engine, old.where(place > sa.tuple_(*map(sa.literal, last))).limit(BATCH)):
            async with engine.begin() as c:
                for r in rows:
                    value = {"sealed": cipher.encrypt(cipher.decrypt(r["sealed"]))}
                    change = sa.update(table).where(table.c.prefix == r["prefix"], table.c.key == r["key"], sealed == r["sealed"]).values(value=value)
                    done += (await c.execute(change)).rowcount
            last = (rows[-1]["prefix"], rows[-1]["key"])
        yield "store", done
    finally:
        await engine.dispose()


async def _all(engine: AsyncEngine, query: Any) -> list[Any]:
    async with engine.connect() as c:
        return list((await c.execute(query)).mappings())
