from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Coroutine
from typing import Any

import boxlite

from agentburst.agent_runtime.sandbox.shell import IMAGE, ShellMachine, limited
from agentburst.config.settings import SandboxSettings


class MicroVmSandboxes:
    """BoxLite: every sandbox is a virtual machine with its own kernel, on this machine. Needs /dev/kvm.

    BoxLite runs inside this process and its folder belongs to one process, so the machines end with it.
    """

    def __init__(self, settings: SandboxSettings) -> None:
        self._s = settings
        self._ends: dict[str, float] = {}
        self._loop = asyncio.new_event_loop()  # the library is asynchronous, deepagents calls from threads
        threading.Thread(target=self._loop.run_forever, name="microvm", daemon=True).start()
        try:
            self._runtime: Any = boxlite.Boxlite.default()
        except BaseException as e:  # such as a folder that another process uses, reported as a Rust panic
            raise RuntimeError(f"BoxLite cannot start: {e}") from None
        self.wait(self._remove_left_over(), 60)

    def wait(self, work: Coroutine[Any, Any, Any], seconds: float) -> Any:
        return asyncio.run_coroutine_threadsafe(work, self._loop).result(seconds)

    async def _remove_left_over(self) -> None:
        for info in await self._runtime.list_info():
            await self._runtime.remove(info.id, force=True)

    def open(self, name: str) -> tuple[Any, Any]:
        return self.wait(self._start(name), 300)

    async def _start(self, name: str) -> tuple[Any, Any]:
        s = self._s
        for old in [n for n, end in self._ends.items() if end < time.monotonic()]:
            await self._remove(old)
        if name in self._ends:
            await self._remove(name)
        mode = "enabled" if s.network else "disabled"
        network = boxlite.OutboundNetworkSpec(mode=mode, allow_net=list(s.allowed_hosts) if s.network else [])
        security = None if s.jailer else boxlite.SecurityOptions(jailer_enabled=False)
        options = boxlite.BoxOptions(
            advanced=boxlite.AdvancedBoxOptions(security=security) if security else None,
            image=s.image or IMAGE,
            cpus=max(1, round(s.cpus)),
            memory_mib=s.memory_mb,
            network=boxlite.NetworkSpec(outbound=network),
        )
        box = await self._runtime.create(options, name=name)
        self._ends[name] = time.monotonic() + s.lifetime_seconds
        await box.start()
        await (await box.exec("mkdir", ["-p", s.work_dir, s.temp_dir])).wait()
        return MicroVm(self, box, name, s), name

    async def _remove(self, name: str) -> None:
        self._ends.pop(name, None)
        with contextlib.suppress(boxlite.BoxliteError):
            await self._runtime.remove(name, force=True)

    def close(self, handle: Any) -> None:
        self.wait(self._remove(handle), 60)


class MicroVm(ShellMachine):
    def __init__(self, owner: MicroVmSandboxes, box: Any, name: str, settings: SandboxSettings) -> None:
        super().__init__(name, settings)
        self._owner, self._box = owner, box

    def _run(self, script: str, env: dict[str, str], seconds: int) -> tuple[int, bytes]:
        return self._owner.wait(self._exec(script, env, seconds), seconds + 15)

    async def _exec(self, script: str, env: dict[str, str], seconds: int) -> tuple[int, bytes]:
        program, *arguments = limited(script, seconds)
        given = [*self._s.variables.items(), *env.items()]
        running = await self._box.exec(program, arguments, env=given, cwd=self._s.work_dir)

        async def read(stream: Any) -> str:
            kept, size = [], 0
            async for piece in stream:
                if size <= 2 * self._s.max_output:
                    kept.append(piece)
                    size += len(piece)
            return "".join(kept)

        out, err, done = await asyncio.gather(read(running.stdout()), read(running.stderr()), running.wait())
        # A command that a signal ended is reported as its negative number, a shell says 128 more than it.
        code = 128 - done.exit_code if done.exit_code < 0 else done.exit_code
        return code, (out + err).encode()
