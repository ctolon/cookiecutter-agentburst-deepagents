from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from typing import Any

from microsandbox import (
    DestGroup,
    Destination,
    ExecTimeoutError,
    Network,
    NetworkPolicy,
    Protocol,
    Rule,
    Sandbox,
    SandboxAlreadyExistsError,
    SandboxNotFoundError,
    SandboxNotRunningError,
    SecurityProfile,
)

from agentburst.agent_runtime.sandbox.shell import IMAGE, ShellMachine, capped, limited
from agentburst.config.settings import SandboxSettings


def network(s: SandboxSettings) -> Network:
    if not s.network:
        return Network(policy=NetworkPolicy.none())
    if not s.allowed_hosts:  # the internet, but neither this machine nor the networks around it
        rules = (Rule.allow(destination=Destination.group(DestGroup.PUBLIC)), *Rule.allow_dns())
        return Network(policy=NetworkPolicy(rules=rules))
    hosts = (Rule.allow(destination=Destination.domain(h), protocol=Protocol.TCP, port=443) for h in s.allowed_hosts)
    return Network(policy=NetworkPolicy(rules=(*hosts, *Rule.allow_dns())))


class MicrosandboxSandboxes:
    """microsandbox: every sandbox is a virtual machine with its own kernel, without a server. Needs /dev/kvm.

    Every process of this machine with the same MSB_HOME finds the machine of a conversation.
    """

    def __init__(self, settings: SandboxSettings) -> None:
        self._s = settings
        self._loop = asyncio.new_event_loop()  # the library is asynchronous, deepagents calls from threads
        threading.Thread(target=self._loop.run_forever, name="microsandbox", daemon=True).start()

    def wait(self, work: Coroutine[Any, Any, Any], seconds: float) -> Any:
        return asyncio.run_coroutine_threadsafe(work, self._loop).result(seconds)

    def open(self, name: str) -> tuple[Any, Any]:
        machine = self.wait(self._find_or_start(name), 300)
        return Microsandbox(self, machine, name, self._s), machine

    async def _find_or_start(self, name: str) -> Any:
        s, full = self._s, f"agentburst-{name}"
        for _ in range(2):
            try:
                return await Sandbox.get(full)
            except (SandboxNotFoundError, SandboxNotRunningError):
                pass
            try:
                machine = await Sandbox.create(
                    full, image=s.image or IMAGE, cpus=max(1, round(s.cpus)), memory=s.memory_mb, network=network(s),
                    max_duration=s.lifetime_seconds, ephemeral=True, security=SecurityProfile.RESTRICTED,
                )  # fmt: skip
            except SandboxAlreadyExistsError:  # another process has just started it
                continue
            await machine.exec("mkdir", ["-p", s.work_dir, s.temp_dir], cwd="/")
            return machine
        raise RuntimeError(f"the sandbox {full} is in an unknown state; remove it with: msb rm -f {full}")

    def close(self, handle: Any) -> None:
        self.wait(handle.destroy(force=True), 60)


class Microsandbox(ShellMachine):
    def __init__(self, owner: MicrosandboxSandboxes, machine: Any, name: str, settings: SandboxSettings) -> None:
        super().__init__(name, settings)
        self._owner, self.machine = owner, machine

    def _run(self, script: str, env: dict[str, str], seconds: int) -> tuple[int, bytes]:
        return self._owner.wait(self._exec(script, env, seconds), seconds + 20)

    async def _exec(self, script: str, env: dict[str, str], seconds: int) -> tuple[int, bytes]:
        program, *arguments = limited(capped(script, self._most), seconds)
        try:
            done = await self.machine.exec(program, arguments, env={**self._s.variables, **env}, cwd=self._s.work_dir, timeout=seconds + 10)
        except ExecTimeoutError:
            return 137, b""
        code = 137 if done.exit_code < 0 else done.exit_code  # ended by a signal, and it does not say which
        return code, done.stdout_bytes + done.stderr_bytes
