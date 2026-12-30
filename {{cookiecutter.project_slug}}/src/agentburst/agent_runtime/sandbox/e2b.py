from __future__ import annotations

from typing import Any

from e2b import Sandbox
from langchain_e2b import E2BSandbox

from agentburst.agent_runtime.sandbox.shell import Capped
from agentburst.config.settings import SandboxSettings


class Machine(Capped, E2BSandbox): ...


class E2BSandboxes:
    def __init__(self, settings: SandboxSettings) -> None:
        self._s = settings

    def open(self, name: str) -> tuple[Any, Any]:
        key = self._s.api_key.get_secret_value() if self._s.api_key else None
        # A server of your own may write its keys in another form.
        own: Any = {"api_url": self._s.url, "validate_api_key": False} if self._s.url else {}
        sandbox = Sandbox.create(
            template=self._s.image,
            timeout=self._s.lifetime_seconds,
            metadata={"thread": name},
            allow_internet_access=self._s.network,
            api_key=key,
            **own,
        )
        machine = Machine(sandbox=sandbox, timeout=self._s.command_seconds)
        machine.most = self._s.max_transfer_mb * 2**20
        return machine, sandbox

    def close(self, handle: Any) -> None:
        handle.kill()
