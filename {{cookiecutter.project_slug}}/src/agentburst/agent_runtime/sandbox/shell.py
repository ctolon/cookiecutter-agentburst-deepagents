"""A machine that can only run commands. Files travel in commands too, so a provider implements `_run` and no more."""

from __future__ import annotations

import base64
import shlex
from abc import abstractmethod
from pathlib import PurePosixPath
from typing import Any

from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse
from deepagents.backends.sandbox import BaseSandbox

IMAGE = "python:3.14-slim"
WORKDIR = "/workspace"
MAX_OUTPUT = 200_000
MOST = 64 * 2**20  # what one command may send back, also as the content of a file
CHUNK = 90_000  # base64 characters per command; one argument may have at most 128 KiB


def limited(script: str, seconds: int) -> list[str]:
    """`timeout` ends the command inside the machine, so it cannot outlive its limit."""
    return ["timeout", "-s", "KILL", str(seconds), "sh", "-c", script]


# Both outputs stay apart, the exit code is that of the script, and a script that writes on is not ended by it.
CAPPED = (
    "exec 5>&1; code=$( ( ( (sh -c \"$1\" 3>&- 4>&- 5>&-; echo $? >&4) 2>&3 | (head -c MOST >&5; cat >/dev/null) ) "
    "3>&1 4>&6 5>&5 | (head -c MOST >&2; cat >/dev/null) ) 6>&1); exit $code"
).replace("MOST", str(MOST))


def capped(script: str) -> str:
    """The same script, but the machine itself drops what comes after `MOST`. For providers that collect all output first."""
    return shlex.join(["sh", "-c", CAPPED, "sh", script])


class Kept(bytearray):
    """The beginning of an output that may never end. What comes after `MOST` is read and dropped."""

    def take(self, piece: bytes | None) -> None:
        self.extend((piece or b"")[: max(0, MOST - len(self))])


class Capped:
    """Before a machine of another package that has no limit of its own."""

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        return super().execute(capped(command), timeout=timeout)  # type: ignore[misc]


class ShellMachine(BaseSandbox):
    def __init__(self, name: str, command_seconds: int) -> None:
        self._name, self._seconds = name, command_seconds

    @property
    def id(self) -> str:
        return self._name

    @abstractmethod
    def _run(self, script: str, env: dict[str, str], seconds: int) -> tuple[int, bytes]:
        """Run `limited(script, seconds)` in the work folder. Returns its exit code and output."""

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        seconds = max(1, timeout or self._seconds)
        code, output = self._run(command, {}, seconds)
        text = output[:MAX_OUTPUT].decode(errors="replace")
        if code == 137:
            text += f"\n[stopped: more than {seconds} seconds or too much memory]"
        return ExecuteResponse(output=text, exit_code=code, truncated=len(output) > MAX_OUTPUT)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=p, error=self._write(p, data)) for p, data in files]

    def _write(self, path: str, data: bytes) -> Any:
        if not PurePosixPath(path).is_absolute():
            return "invalid_path"
        encoded = base64.b64encode(data).decode()
        pieces = [encoded[i : i + CHUNK] for i in range(0, len(encoded), CHUNK)] or [""]
        for n, piece in enumerate(pieces):
            script = f'mkdir -p "$(dirname "$T")" && printf %s "$B" | base64 -d {">>" if n else ">"} "$T"'
            code, _ = self._run(script, {"T": path, "B": piece}, 60)
            if code:
                return "permission_denied"
        return None

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        out = []
        for path in paths:
            script = '[ -d "$T" ] && exit 3; [ -e "$T" ] || exit 4; base64 -w0 "$T"'
            code, output = self._run(script, {"T": path}, 60)
            error: Any = {0: None, 3: "is_directory", 4: "file_not_found"}.get(code, "permission_denied")
            content = None if error else base64.b64decode(output)
            out.append(FileDownloadResponse(path=path, content=content, error=error))
        return out
