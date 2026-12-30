"""What a conversation can do in its sandbox, and what it cannot. Against docker, or what SANDBOX_TEST describes."""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

#% if cookiecutter.skills
from agentburst.adapters.skills.library import OWN as SKILLS
#% endif
from agentburst.agent_runtime.sandbox import base
from agentburst.config.settings import SandboxSettings
from agentburst.domain.models import new_id
from tests.conftest import running
from tests.integration.test_api import make_agent
from tests.integration.test_runs import resume

GIVEN = json.loads(os.environ.get("SANDBOX_TEST") or '{"provider": "docker"}')
KIND = GIVEN["provider"]
HOME = "/sandbox" if KIND == "openshell" else GIVEN.get("work_dir", "/workspace")
SKILLS_AT = SandboxSettings.model_validate(GIVEN).skills_at
USER = {"openshell": "1000", "microvm": "0", "microsandbox": "0"}.get(KIND, "10001")

pytestmark = [
    pytest.mark.contract,
    pytest.mark.timeout(300),
    pytest.mark.skipif(KIND not in base.PROVIDERS, reason="SANDBOX_TEST does not name a provider of this project"),
]


@pytest.fixture
def sandbox(monkeypatch: pytest.MonkeyPatch) -> Any:
    limits = {"lifetime_seconds": 300, "command_seconds": 20, "memory_mb": 256}
    settings = SandboxSettings.model_validate({**limits, **GIVEN})
    thread = {"thread_id": new_id()}
    monkeypatch.setattr(base, "get_config", lambda: {"configurable": thread})
    using, handles = base.provider(settings), []
    start = using.open

    def remember(name: str) -> tuple[Any, Any]:
        machine, handle = start(name)
        handles.append(handle)
        return machine, handle

    monkeypatch.setattr(using, "open", remember)
    s = base.ThreadSandbox(settings, using)
    s.thread = thread  # type: ignore[attr-defined]
    yield s
    for handle in handles:
        s._close(handle)


def test_commands_and_files(sandbox: Any) -> None:
    done = sandbox.execute("echo hi; echo oops >&2\nexit 3")
    assert (done.exit_code, sorted(done.output.split())) == (3, ["hi", "oops"])
    big = bytes(range(256)) * 1000
    results = sandbox.upload_files([(f"{HOME}/a b/x.bin", big), ("relative", b"x")])
    assert [r.error for r in results] == [None, "invalid_path"]
    files = sandbox.download_files([f"{HOME}/a b/x.bin", f"{HOME}/none", HOME])
    assert files[0].content == big and [f.error for f in files[1:]] == ["file_not_found", "is_directory"]
    # deepagents' own file tools run on top of these.
    assert not sandbox.write(f"{HOME}/note.txt", "one\ntwo\n").error
    assert "two" in str(sandbox.read(f"{HOME}/note.txt"))


def test_it_is_locked_down(sandbox: Any) -> None:
    def fails(command: str) -> bool:
        return sandbox.execute(command).exit_code != 0

    assert sandbox.execute("id -u; pwd").output.split() == [USER, HOME]
    assert fails("ls /var/run/docker.sock")
    assert fails("python3 -c \"import socket; socket.create_connection(('1.1.1.1', 443), 2)\"")
    if KIND not in ("microvm", "microsandbox"):  # there the commands are root, of a machine of their own
        assert fails("touch /usr/bin/x")
        assert sandbox.upload_files([("/etc/x", b"x")])[0].error == "permission_denied"
        assert sandbox.execute("grep CapEff /proc/self/status").output.split()[1] == "0" * 16
    slow = sandbox.execute("sleep 77", timeout=1)
    assert slow.exit_code == 137 and "stopped" in slow.output
    assert "sleep\x0077" not in sandbox.execute("cat /proc/[0-9]*/cmdline 2>/dev/null; true").output
    assert sandbox.execute("python3 -c 'x = bytearray(700 * 2**20)'").exit_code != 0
    assert sandbox.execute("echo still here").exit_code == 0


def test_conversations_are_separate_and_survive_another_process(sandbox: Any) -> None:
    first = dict(sandbox.thread)
    sandbox.execute(f"echo secret > {HOME}/s")
    sandbox.thread["thread_id"] = new_id()
    assert sandbox.execute(f"cat {HOME}/s").exit_code != 0
    sandbox.thread.update(first)
    if KIND != "microvm":
        sandbox._open.clear()  # as in another worker process
    assert sandbox.execute(f"cat {HOME}/s").output.strip() == "secret"


#% if cookiecutter.skills
def test_scripts_of_skills_run(sandbox: Any) -> None:
    view = sandbox.with_skills([SKILLS / "example-report"])
    script = f"python3 {SKILLS_AT}/example-report/scripts/check_report.py"
    done = view.execute(f"printf '# Done\\n- a\\n' > r.md && {script} r.md")
    assert (done.exit_code, done.output.strip()) == (0, "ok"), done.output
    sandbox.thread["thread_id"] = new_id()
    assert sandbox.execute(f"ls {SKILLS_AT}").exit_code != 0  # an agent without the skill


#% endif
@pytest.mark.skipif(KIND not in base.KEEPING, reason="this provider keeps nothing")
async def test_files_outlive_the_machine_only_when_persistent(sandbox: Any) -> None:
    for keep, left in (("conversation", ""), ("persistent", "secret")):
        sandbox._s.keep, sandbox.thread["thread_id"] = keep, new_id()
        name = sandbox._name(sandbox.thread["thread_id"])
        sandbox.execute(f"echo secret > {HOME}/s")
        sandbox._close(sandbox._open.pop(name)[1])  # its time is over
        assert sandbox.execute(f"cat {HOME}/s 2>/dev/null; true").output.strip() == left
        await sandbox.forget(sandbox.thread["thread_id"])  # the conversation is deleted
        assert sandbox.execute(f"cat {HOME}/s 2>/dev/null; true").output.strip() == ""
        await sandbox.forget(sandbox.thread["thread_id"])


async def test_commands_know_the_headers_that_are_passed_on(make_settings: Any, user: str) -> None:
    async with running(make_settings(sandbox={**GIVEN, "headers_as_env": {"x-tenant-id": "TENANT_ID"}}), worker=False) as api:
        agent, h = await make_agent(api, sandbox=True), {**api.as_(user), "X-Tenant-Id": "acme's", "X-Other": "no"}
        run = await api.ask(h, "run command echo tenant=$TENANT_ID other=$X_OTHER.", agent["slug"])
        assert "tenant=acme's other=." in run["output"], run
        await api.http.delete(f"/v1/threads/{run['thread_id']}", headers=api.as_(user))


async def test_an_agent_uses_it_with_approval(make_settings: Any, user: str) -> None:
    rules = {"tools": {"execute": {"required": True}}}
    async with running(make_settings(sandbox=GIVEN, hitl=rules), worker=False) as api:
        agent = await make_agent(api, sandbox=True)
        run = await api.ask(api.as_(user), "run command echo $((6*7))", agent["slug"])
        assert run["status"] == "interrupted" and run["approvals"][0]["tool"] == "execute"
        assert "42" in (await resume(api, user, run)).json()["output"]
        await api.http.delete(f"/v1/threads/{run['thread_id']}", headers=api.as_(user))
        #% if cookiecutter.sandbox in ["docker", "all"]
        if KIND == "docker":
            import docker

            mine = {"name": f"agentburst-sandbox-{base.ThreadSandbox._name(run['thread_id'])}"}
            assert not docker.from_env().containers.list(filters=mine)
        #% endif
