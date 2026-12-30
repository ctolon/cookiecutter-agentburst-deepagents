"""Encrypts what agents keep in the LangGraph store (their persistent files) before it reaches the database."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from langgraph.store.base import BaseStore, GetOp, Item, Op, PutOp, Result, SearchItem, SearchOp

from agentburst.adapters.persistence.agent_folder import AgentFolder
from agentburst.adapters.persistence.crypto import Cipher


class EncryptedStore(BaseStore):
    def __init__(self, inner: BaseStore, cipher: Cipher) -> None:
        self._inner, self._cipher = inner, cipher

    def _seal(self, op: Op) -> Op:
        if isinstance(op, PutOp) and op.value is not None:
            return op._replace(value={"sealed": self._cipher.encrypt(op.value)}, index=False)
        if isinstance(op, SearchOp) and (op.filter or op.query):
            raise NotImplementedError("encrypted items cannot be searched by content")
        return op

    def _open(self, op: Op, result: Result) -> Result:
        def plain(item: Any) -> Any:
            value = self._cipher.decrypt(item.value["sealed"])
            fields: dict[str, Any] = {
                "namespace": item.namespace, "key": item.key, "value": value,
                "created_at": item.created_at, "updated_at": item.updated_at,
            }  # fmt: skip
            return SearchItem(**fields, score=item.score) if isinstance(item, SearchItem) else Item(**fields)

        if isinstance(op, GetOp):
            return plain(result) if result else None
        return [plain(x) for x in result] if isinstance(op, SearchOp) else result  # type: ignore[union-attr]

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        given = list(ops)
        results = self._inner.batch([self._seal(op) for op in given])
        return [self._open(op, r) for op, r in zip(given, results, strict=True)]

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        given = list(ops)
        results = await self._inner.abatch([self._seal(op) for op in given])
        return [self._open(op, r) for op, r in zip(given, results, strict=True)]


class FolderStore(BaseStore):
    """The part of LangGraph's store that agents' files need, on ordinary files: the last part of a namespace is a user."""

    def __init__(self, files: AgentFolder) -> None:
        self._files = files

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        return asyncio.run(self.abatch(ops))  # deepagents calls it from a thread of its own

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return [await self._do(op) for op in ops]

    async def delete_all(self, namespace: tuple[str, ...]) -> int:
        return await self._files.delete(_owner(namespace))

    async def purge(self, before: datetime) -> int:
        return await self._files.purge(before)

    async def _do(self, op: Op) -> Any:
        if isinstance(op, PutOp):
            owner = _owner(op.namespace)
            if op.value is None:
                await self._files.delete(owner, op.key)
            else:
                await self._files.write(owner, op.key, _bytes(op.value))
            return None
        if isinstance(op, GetOp):
            return await self._item(Item, op.namespace, op.key)
        if isinstance(op, SearchOp) and not (op.filter or op.query):
            keys = [k for k in await self._files.paths(_owner(op.namespace_prefix)) if k[-1] != "/"]
            found = [await self._item(SearchItem, op.namespace_prefix, k) for k in keys[op.offset : op.offset + op.limit]]
            return [x for x in found if x]
        raise NotImplementedError("files in a folder are only read, written and listed")

    async def _item(self, kind: Any, namespace: tuple[str, ...], key: str) -> Any:
        try:
            data = await self._files.read(_owner(namespace), key)
        except ValueError:  # a path that cannot exist
            data = None
        if data is None:
            return None
        try:
            value = {"content": data.decode(), "encoding": "utf-8"}
        except UnicodeDecodeError:
            value = {"content": base64.b64encode(data).decode(), "encoding": "base64"}
        when = datetime.now(UTC)
        return kind(namespace=namespace, key=key, value=value, created_at=when, updated_at=when)


def _owner(namespace: tuple[str, ...]) -> str:
    return f"user/{namespace[-1]}"


def _bytes(value: Mapping[str, Any]) -> bytes:
    content = value["content"]
    text = "\n".join(content) if isinstance(content, list) else content
    return base64.b64decode(text) if value.get("encoding") == "base64" else text.encode()
