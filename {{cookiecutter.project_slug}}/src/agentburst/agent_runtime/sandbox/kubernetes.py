from __future__ import annotations

import contextlib
import shlex
import time
from typing import Any

from k8s_agent_sandbox.models import SandboxdInClusterConnectionConfig, SandboxdPodTunnelConnectionConfig
from k8s_agent_sandbox.sandbox_client import SandboxClient

from agentburst.agent_runtime.sandbox.shell import ShellMachine, capped, limited
from agentburst.config.settings import SandboxSettings


class KubernetesSandboxes:
    """Pods from a warm pool of kubernetes-sigs/agent-sandbox, see kubernetes/sandbox/pool.yaml.

    That file decides about image, limits and network. The cluster is the one of the kubeconfig, or the one this runs in.
    """

    def __init__(self, settings: SandboxSettings) -> None:
        self._s = settings
        connection: Any = (
            SandboxdPodTunnelConnectionConfig()
            if settings.connection == "port-forward"
            else SandboxdInClusterConnectionConfig(mode=settings.connection)
        )
        self._client: Any = SandboxClient(connection_config=connection)

    def open(self, name: str) -> tuple[Any, Any]:
        claim = f"agentburst-{name}"
        sandbox = self._client.create_sandbox(
            self._s.pool,
            namespace=self._s.namespace,
            claim_name=claim,
            adopt_existing=True,  # started by another process
            shutdown_after_seconds=self._s.lifetime_seconds,
        )
        return KubernetesSandbox(sandbox, claim, self._s), claim

    def close(self, handle: Any) -> None:
        self._client.delete_sandbox(handle, namespace=self._s.namespace)


class KubernetesSandbox(ShellMachine):
    def __init__(self, sandbox: Any, claim: str, settings: SandboxSettings) -> None:
        super().__init__(claim, settings.command_seconds)
        self._sandbox = sandbox

    def _run(self, script: str, env: dict[str, str], seconds: int) -> tuple[int, bytes]:
        # Commands start in the root folder of sandboxd, /workspace.
        command = shlex.join(limited(capped(script), seconds))
        try:
            done = self._sandbox.commands.run(command, timeout=seconds + 10, env=env)
        except RuntimeError:  # too much memory ends the whole container; it starts again with its files
            self._wait_for_restart()
            return 137, b""
        return done.exit_code, (done.stdout + done.stderr).encode()

    def _wait_for_restart(self) -> None:
        end = time.monotonic() + 30
        while time.monotonic() < end:
            time.sleep(1)
            with contextlib.suppress(RuntimeError):
                self._sandbox.commands.run("true", timeout=5)
                return
