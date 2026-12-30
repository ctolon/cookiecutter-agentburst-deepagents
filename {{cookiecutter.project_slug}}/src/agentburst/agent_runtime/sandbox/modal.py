from __future__ import annotations

from typing import Any

import modal
from langchain_modal import ModalSandbox

from agentburst.agent_runtime.sandbox.shell import Capped
from agentburst.config.settings import SandboxSettings


class Machine(Capped, ModalSandbox): ...


class ModalSandboxes:
    """Modal reads its token from MODAL_TOKEN_ID and MODAL_TOKEN_SECRET, not from sandbox.api_key."""

    def __init__(self, settings: SandboxSettings) -> None:
        self._s = settings

    def open(self, name: str) -> tuple[Any, Any]:
        s = self._s
        image = modal.Image.from_registry(s.image) if s.image else modal.Image.debian_slim()
        sandbox = modal.Sandbox.create(
            app=modal.App.lookup("agentburst-sandbox", create_if_missing=True),
            image=image,
            timeout=s.lifetime_seconds,
            cpu=s.cpus,
            memory=s.memory_mb,
            block_network=not s.network,
        )
        machine = Machine(sandbox=sandbox)
        machine.most = s.max_transfer_mb * 2**20
        return machine, sandbox

    def close(self, handle: Any) -> None:
        handle.terminate()
