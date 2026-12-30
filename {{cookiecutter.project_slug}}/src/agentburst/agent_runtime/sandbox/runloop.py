from __future__ import annotations

from typing import Any

from langchain_runloop import RunloopSandbox
from runloop_api_client import RunloopSDK

from agentburst.config.settings import SandboxSettings


class RunloopSandboxes:
    def __init__(self, settings: SandboxSettings) -> None:
        self._s = settings
        self._client = RunloopSDK(
            bearer_token=settings.api_key.get_secret_value() if settings.api_key else None
        )

    def open(self, name: str) -> tuple[Any, Any]:
        devbox = self._client.devbox.create(
            name=f"agentburst-{name}",
            launch_parameters={"keep_alive_time_seconds": self._s.lifetime_seconds},
        )
        return RunloopSandbox(devbox=devbox), devbox

    def close(self, handle: Any) -> None:
        handle.shutdown()
