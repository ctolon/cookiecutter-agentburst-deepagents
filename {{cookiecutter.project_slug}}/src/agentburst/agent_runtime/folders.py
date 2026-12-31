"""Folders that are kept elsewhere, such as /artifacts, as file backends of deepagents."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

from deepagents.backends import StateBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileDownloadResponse,
    FileInfo,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from deepagents.backends.utils import create_file_data, file_data_to_string

REFUSED = (ValueError, OSError)


class _Files(StateBackend):
    """The library's own reading, searching and editing, over files that are already here."""

    def __init__(self, files: dict[str, Any]) -> None:
        super().__init__()
        self.files, self.changed = files, dict[str, Any]()

    def _read_files(self) -> dict[str, Any]:
        return self.files

    def _send_files_update(self, update: dict[str, Any]) -> None:
        self.changed |= update


def _packed(data: bytes) -> dict[str, Any]:
    try:
        return {**create_file_data(data.decode())}
    except UnicodeDecodeError:
        return {**create_file_data(base64.b64encode(data).decode(), encoding="base64")}


class KeptFolder(BackendProtocol):
    """`open_` finds the folder of the current run. Paths come without the folder's own name in front."""

    def __init__(self, name: str, open_: Callable[[], Any]) -> None:
        self._name, self._open = name, open_

    async def _load(self, *paths: str) -> _Files:
        folder, out = self._open(), {}
        for path in paths or [p.removeprefix(self._name) for p in await folder.paths()]:
            if (data := await folder.read("", self._name + path)) is not None:
                out[path] = _packed(data)
        return _Files(out)

    async def als(self, path: str) -> LsResult:
        start, found = path.rstrip("/") + "/", dict[str, FileInfo]()
        for full, size in (await self._open().paths()).items():
            here = full.removeprefix(self._name)
            if here.startswith(start):
                name, inside, _ = here.removeprefix(start).partition("/")
                found[name] = {"path": f"{start}{name}/", "is_dir": True} if inside else {"path": start + name, "is_dir": False, "size": size}
        return LsResult(entries=[found[n] for n in sorted(found)])

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return (await self._load(file_path)).read(file_path, offset, limit)

    async def agrep(self, pattern: str, path: str | None = None, glob: str | None = None, *, max_count: int | None = None, ignore_case: bool = False) -> GrepResult:
        return (await self._load()).grep(pattern, path, glob, max_count=max_count, ignore_case=ignore_case)

    async def aglob(self, pattern: str, path: str | None = None) -> GlobResult:
        names = [p.removeprefix(self._name) for p in await self._open().paths()]
        return _Files({n: _packed(b"") for n in names}).glob(pattern, path)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        try:
            await self._open().write("", self._name + file_path, content.encode())
        except REFUSED as e:
            return WriteResult(error=f"Error: {e}")
        return WriteResult(path=file_path)

    async def aedit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        files = await self._load(file_path)
        done = files.edit(file_path, old_string, new_string, replace_all)
        if done.error or not files.changed:
            return done
        written = await self.awrite(file_path, file_data_to_string(files.changed[file_path]))
        return EditResult(error=written.error) if written.error else done

    async def adelete(self, file_path: str) -> DeleteResult:
        try:
            gone = await self._open().delete("", self._name + file_path)
        except REFUSED as e:
            return DeleteResult(error=f"Error: {e}")
        return DeleteResult(path=file_path) if gone else DeleteResult(error=f"Error: File '{file_path}' not found")

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        out = []
        for path, data in files:
            try:
                await self._open().write("", self._name + path, data)
                out.append(FileUploadResponse(path=path))
            except REFUSED as e:
                out.append(FileUploadResponse(path=path, error=str(e)))
        return out

    async def adownload_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        out = []
        for path in paths:
            data = await self._open().read("", self._name + path)
            out.append(FileDownloadResponse(path=path, content=data, error=None if data is not None else "file_not_found"))
        return out
