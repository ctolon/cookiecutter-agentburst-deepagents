from __future__ import annotations

import math
from typing import Any

from daytona import CreateSandboxFromImageParams, CreateSandboxFromSnapshotParams, Daytona, DaytonaConfig
from langchain_daytona import DaytonaSandbox

from agentburst.agent_runtime.sandbox.shell import Capped
from agentburst.config.settings import SandboxSettings


class Machine(Capped, DaytonaSandbox): ...


class DaytonaSandboxes:
    def __init__(self, settings: SandboxSettings) -> None:
        self._s = settings
        key = settings.api_key.get_secret_value() if settings.api_key else None
        given: dict[str, Any] = {"api_key": key, "api_url": settings.url}
        given = {k: v for k, v in given.items() if v}
        self._client = Daytona(DaytonaConfig(**given)) if given else Daytona()

    def open(self, name: str) -> tuple[Any, Any]:
        # Daytona counts idle time, in minutes. A stopped sandbox is deleted at once.
        common: dict[str, Any] = {
            "labels": {"thread": name},
            "auto_stop_interval": math.ceil(self._s.lifetime_seconds / 60),
            "auto_delete_interval": 0,
            "network_block_all": not self._s.network,
        }
        params = (
            CreateSandboxFromImageParams(image=self._s.image, **common)
            if self._s.image
            else CreateSandboxFromSnapshotParams(**common)
        )
        sandbox = self._client.create(params)
        machine = Machine(sandbox=sandbox, timeout=self._s.command_seconds)
        machine.most = self._s.max_transfer_mb * 2**20
        return machine, sandbox

    def close(self, handle: Any) -> None:
        self._client.delete(handle)
