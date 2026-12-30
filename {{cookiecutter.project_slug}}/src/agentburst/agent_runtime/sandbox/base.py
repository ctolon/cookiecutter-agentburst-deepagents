"""One isolated machine per conversation or per run, opened on first use, behind deepagents' sandbox interface."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import shlex
import logging
import threading
import time
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse
from deepagents.backends.sandbox import BaseSandbox
from langgraph.config import get_config

from agentburst.adapters.extras import needs
from agentburst.agent_runtime.forwarding import current_run, forwarded
from agentburst.config.settings import SandboxSettings

log = logging.getLogger(__name__)
PROVIDERS = {
    #% if cookiecutter.sandbox in ["docker", "all"]
    "docker": "docker:DockerSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["pod", "all"]
    "pod": "pod:PodSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["opensandbox", "all"]
    "opensandbox": "opensandbox:OpenSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["openshell", "all"]
    "openshell": "openshell:OpenShellSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["kubernetes", "all"]
    "kubernetes": "kubernetes:KubernetesSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["microvm", "all"]
    "microvm": "microvm:MicroVmSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["microsandbox", "all"]
    "microsandbox": "microsandbox:MicrosandboxSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["e2b", "all"]
    "e2b": "e2b:E2BSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["daytona", "all"]
    "daytona": "daytona:DaytonaSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["modal", "all"]
    "modal": "modal:ModalSandboxes",
    #% endif
    #% if cookiecutter.sandbox in ["runloop", "all"]
    "runloop": "runloop:RunloopSandboxes",
    #% endif
}


GONE = "The sandbox ended, and its files are gone with it. The next command starts a new one."
KEEPING = ("docker", "pod")  # providers whose machines can leave their files behind
PLACED = ("docker", "pod", "opensandbox", "microsandbox", "microvm")  # providers whose folders this process chooses


def skill_files(folder: Path, at: str) -> list[tuple[str, bytes]]:
    files = [f for f in sorted(folder.rglob("*")) if f.is_file() and "__pycache__" not in f.parts]
    return [(f"{at}/{folder.name}/{f.relative_to(folder).as_posix()}", f.read_bytes()) for f in files]


def with_headers(command: str, names: dict[str, str]) -> str:
    """The command with the client's headers as variables; see sandbox.headers_as_env."""
    variables = {header.lower(): variable for header, variable in names.items()}
    sent = forwarded(list(variables))
    return "".join(f"export {variables[k]}={shlex.quote(v)}; " for k, v in sent.items()) + command


class SandboxProvider(Protocol):
    def open(self, name: str) -> tuple[Any, Any]:
        """Start a machine, or find the running one called `name`. Returns (deepagents backend, handle)."""
        ...

    def close(self, handle: Any) -> None:
        """Stop the machine now. It also stops by itself after sandbox.lifetime_seconds."""
        ...

    def forget(self, name: str) -> None:
        """Remove the machine called `name` with the files it keeps. Only for sandbox.keep: persistent."""
        raise NotImplementedError


def provider(settings: SandboxSettings) -> SandboxProvider:
    return provider_class(settings.provider)(settings)


def provider_class(name: str) -> Any:
    module, _, wanted = PROVIDERS[name].partition(":")
    with needs(f"sandbox provider '{name}'", name):
        return getattr(import_module(f"agentburst.agent_runtime.sandbox.{module}"), wanted)


class ThreadSandbox(BaseSandbox):
    """Sends every call to the machine of the conversation that is running.

    docker, pod, opensandbox, openshell, kubernetes and microsandbox (on one machine) find the machine of a conversation
    from every process. The others are remembered per process: a conversation that continues in another worker gets a new
    one there. Keep results in /memories/ or in tool output, not here.
    """

    def __init__(self, settings: SandboxSettings, using: SandboxProvider | None = None) -> None:
        if settings.provider not in PROVIDERS:
            raise RuntimeError(f"sandbox provider '{settings.provider}' is not part of this project")
        if settings.keep == "persistent" and settings.provider not in KEEPING:
            raise RuntimeError(f"sandbox.keep: persistent works with {' and '.join(KEEPING)}, not with {settings.provider}")
        if settings.provider not in PLACED and not settings.usual_folders:
            raise RuntimeError(f"sandbox.work_dir and temp_dir cannot be chosen for {settings.provider}, only for {', '.join(PLACED)}")
        if using is None:
            provider_class(settings.provider)  # a missing package is found when the application starts
        # Created on first use: some clients refuse to exist without a key, and most conversations need none.
        self._s, self._skills = settings, list[Path]()
        self._using = [using] if using else list[SandboxProvider]()
        self._given: dict[str, set[str]] = {}
        self._open: dict[str, tuple[Any, Any, float]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @property
    def _provider(self) -> SandboxProvider:
        with self._guard:
            if not self._using:
                self._using.append(provider(self._s))
            return self._using[0]

    def with_skills(self, folders: list[Path]) -> ThreadSandbox:
        """The same machines, with the files of these skills in them."""
        view = copy.copy(self)
        view._skills = folders
        return view

    @staticmethod
    def _name(thread_id: str) -> str:
        return hashlib.sha256(thread_id.encode()).hexdigest()[:32]

    def _key(self) -> str:
        run = current_run.get() if self._s.keep == "run" else None
        return self._name(run.run_id if run else get_config().get("configurable", {})["thread_id"])

    def _current(self) -> Any:
        name = self._key()
        with self._guard:
            lock = self._locks.setdefault(name, threading.Lock())
        with lock:  # two tool calls of one step must not open two machines
            found = self._open.get(name)
            # A margin, so a machine does not disappear in the middle of a command.
            if not found or time.monotonic() - found[2] > self._s.lifetime_seconds - self._s.command_seconds:
                self._forget_old()
                found = self._open[name] = (*self._provider.open(name), time.monotonic())
                self._given[name] = set()
            self._give_skills(found[0], self._given[name])
            return found[0]

    def _give_skills(self, machine: Any, given: set[str]) -> None:
        for folder in self._skills:
            if str(folder) not in given:  # new files of a skill come from another folder
                failed = [f.path for f in machine.upload_files(skill_files(folder, self._s.skills_at)) if f.error]
                if failed:
                    raise RuntimeError(f"could not copy {', '.join(failed)}")
                given.add(str(folder))

    def _forget_old(self) -> None:
        with self._guard:
            for name, (_, _, opened) in list(self._open.items()):
                if time.monotonic() - opened > self._s.lifetime_seconds:
                    del self._open[name]
                    self._locks.pop(name, None)
                    self._given.pop(name, None)

    @property
    def id(self) -> str:
        return "thread-sandbox"

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        limit = min(timeout or self._s.command_seconds, self._s.command_seconds)
        try:
            machine = self._current()
        except Exception:  # no key, no network, quota: the model can still answer without the sandbox
            log.exception("the sandbox could not be started")
            return ExecuteResponse(output="The sandbox could not be started. Do not try again.", exit_code=1)
        try:
            return machine.execute(with_headers(command, self._s.headers_as_env), timeout=limit)
        except Exception:
            self._lost()
            return ExecuteResponse(output=GONE, exit_code=1)

    def _lost(self) -> None:
        """Another process may have started the machine, so it can end earlier than this one thinks.

        The command is not repeated by itself: it may have done something before.
        """
        log.exception("a sandbox does not answer any more")  # noqa: LOG004 - called where one was caught
        self._open.pop(self._key(), None)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        try:
            return self._current().upload_files(files)
        except Exception:
            self._lost()
            return [FileUploadResponse(path=p, error=GONE) for p, _ in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        try:
            return self._current().download_files(paths)
        except Exception:
            self._lost()
            return [FileDownloadResponse(path=p, error=GONE) for p in paths]

    async def forget(self, of: str) -> None:
        """The conversation is deleted, or the run is over."""
        name = self._name(of)
        found = self._open.pop(name, None)
        self._locks.pop(name, None)
        if found:
            await asyncio.to_thread(self._close, found[1])
        if self._s.provider in KEEPING and (not found or self._s.keep == "persistent"):  # opened by another process
            with contextlib.suppress(Exception):  # retention tries again with nothing to find; the label shows leftovers
                await asyncio.to_thread(self._provider.forget, name)

    def _close(self, handle: Any) -> None:
        with contextlib.suppress(Exception):
            self._provider.close(handle)

    async def close(self) -> None:
        """Machines are left running for other processes; their lifetime ends them."""
