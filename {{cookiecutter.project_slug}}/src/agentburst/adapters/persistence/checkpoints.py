"""Where LangGraph keeps the steps of a conversation and the files of the agents: beside the application's own tables, in a SQLite file, or in a folder."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.store.base import BaseStore

from agentburst.adapters.extras import needs
from agentburst.adapters.persistence.agent_folder import AgentFolder
from agentburst.adapters.persistence.checkpoint_folder import FolderSaver
from agentburst.adapters.persistence.crypto import Cipher
from agentburst.adapters.persistence.dialect import beside, is_sqlite
from agentburst.adapters.persistence.store import EncryptedStore, FolderStore
from agentburst.config.settings import DatabaseSettings, Settings

STATE_FILE = "state.db"


class _ForLangGraph:
    """The type that LangGraph stores with a value then ends with the name of the key."""

    def __init__(self, cipher: Cipher) -> None:
        self._cipher = cipher

    def encrypt(self, plaintext: bytes) -> tuple[str, bytes]:
        return self._cipher.lock(plaintext)

    def decrypt(self, ciphername: str, ciphertext: bytes) -> bytes:
        return self._cipher.unlock(ciphername, ciphertext)


def renew(kind: str, data: bytes, cipher: Cipher) -> tuple[str, bytes]:
    """The same value and type with the current key."""
    plain, _, name = kind.partition("+")
    name, sealed = cipher.lock(cipher.unlock(name, data) if name else data)
    return f"{plain}+{name}", sealed


@asynccontextmanager
async def open_checkpoints(s: Settings, cipher: Cipher) -> AsyncGenerator[tuple[BaseCheckpointSaver[Any], BaseStore]]:
    """Both encrypt what they write."""
    serde = EncryptedSerializer(_ForLangGraph(cipher)) if cipher.name else None
    p, root = s.persistence, Path(s.persistence.path)
    used, none = (p.checkpoints, p.agent_files), nullcontext((None, None))
    async with (
        _database(s.database, serde) if "database" in used else none as shared,
        _sqlite(root / STATE_FILE, serde) if "sqlite" in used else none as own,
    ):
        saver, store = {"database": shared, "sqlite": own}.get(p.checkpoints), {"database": shared, "sqlite": own}.get(p.agent_files)
        yield (
            saver[0] if saver and saver[0] else FolderSaver(root / "checkpoints", serde),
            EncryptedStore(store[1], cipher) if store and store[1] else FolderStore(AgentFolder(root / "agents", cipher if p.encrypt_files else None)),
        )


@asynccontextmanager
async def _sqlite(file: Path, serde: Any) -> AsyncGenerator[tuple[BaseCheckpointSaver[Any], BaseStore]]:
    with needs("state in SQLite", "sqlite"):
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        from langgraph.store.sqlite.aio import AsyncSqliteStore

    file.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(file, timeout=30) as steps, aiosqlite.connect(file, timeout=30, isolation_level=None) as files:
        await steps.execute("PRAGMA journal_mode=WAL")
        saver, store = AsyncSqliteSaver(steps, serde=serde), AsyncSqliteStore(files)
        await saver.setup()
        await store.setup()
        yield saver, store


@asynccontextmanager
async def _database(s: DatabaseSettings, serde: Any) -> AsyncGenerator[tuple[BaseCheckpointSaver[Any], BaseStore]]:
    url = s.url.get_secret_value()
    if is_sqlite(url):
        async with _sqlite(Path(beside(url).removeprefix("sqlite:///")), serde) as both:
            yield both
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from langgraph.store.postgres.aio import AsyncPostgresStore
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool: Any = AsyncConnectionPool(
        url, min_size=1, max_size=s.pool_size, open=False, check=AsyncConnectionPool.check_connection,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "connect_timeout": s.connect_timeout},
    )  # fmt: skip
    async with pool:
        yield AsyncPostgresSaver(pool, serde=serde), AsyncPostgresStore(pool)
