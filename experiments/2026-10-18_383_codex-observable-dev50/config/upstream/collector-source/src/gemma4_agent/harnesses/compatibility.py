import asyncio
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.runtime.research_state import tree_digest, write_json
from scripts.runtime.runtime_tools import HEALTH_IMAGE


@dataclass
class CommandResult:
    stdout: str
    stderr: str
    exit_code: int
    status: str


class FixtureSandbox:
    work_dir = "/workspace"

    def __init__(self, container_id: str) -> None:
        self.container_id = container_id

    def write_file(self, name: str, content: str) -> None:
        subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                self.container_id,
                "python3",
                "-c",
                "import sys; from pathlib import Path; Path(sys.argv[1]).write_text(sys.stdin.read())",
                str(Path(self.work_dir) / name),
            ],
            input=content,
            text=True,
            check=True,
            capture_output=True,
        )

    def run_command(self, command: str, timeout: int = 60) -> CommandResult:
        result = subprocess.run(
            ["docker", "exec", "-w", self.work_dir, self.container_id, "bash", "-lc", command],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return CommandResult(result.stdout, result.stderr, result.returncode, "ok")

    def read_fixture(self) -> str:
        result = self.run_command("cat /workspace/example.py")
        if result.exit_code:
            raise ValueError(result.stderr)
        return result.stdout


async def probe_tools(candidate: Path, output: Path) -> None:
    """Exercise native skill dispatch in the frozen Docker image without issue/model inputs."""
    from adk_eval_core.sandbox.base import (  # ty: ignore[unresolved-import]
        AdkSandboxCodeExecutor,
    )
    from adk_submission import (  # ty: ignore[unresolved-import]
        ModelRegistry,
        ToolRegistry,
        compile_submission,
    )
    from google.adk.models.lite_llm import LiteLlm  # ty: ignore[unresolved-import]
    from google.adk.tools.skill_toolset import (  # ty: ignore[unresolved-import]
        _SkillScriptCodeExecutor,
    )

    output.mkdir(parents=True, exist_ok=False)
    container_id = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "-d",
            "--network",
            "none",
            "--cpus",
            "2",
            "--memory",
            "4g",
            HEALTH_IMAGE,
            "sleep",
            "600",
        ],
        text=True,
    ).strip()
    sandbox = FixtureSandbox(container_id)
    observations = []
    original = "def example():\n    return 1\n\nvalue = 1\nother = 1\n"
    try:
        sandbox.run_command("mkdir -p /workspace")
        sandbox.write_file("example.py", original)
        sandbox.write_file("test_example.py", "def test_example():\n    assert True\n")
        executor = AdkSandboxCodeExecutor(sandbox=sandbox, timeout_seconds=60)
        models = ModelRegistry()
        models.register(
            "gemma-4-31b-it-qat-w4a16-ct",
            LiteLlm(model="openai/gemma", api_base="http://127.0.0.1:1/v1"),
        )
        tools = ToolRegistry()
        for name in (
            "run_command",
            "read_file",
            "edit_file",
            "write_file",
            "get_status",
            "submit_patch",
        ):

            def placeholder(command: str = "") -> str:
                return ""

            placeholder.__name__ = name
            tools.register(name, placeholder)
        agent = compile_submission(candidate, tools, models, code_executor=executor)
        stages = agent.sub_agents or [agent]
        available = {}
        for stage in stages:
            for toolset in stage.tools:
                if hasattr(toolset, "_skills"):
                    available.update(toolset._skills)
        dispatcher = _SkillScriptCodeExecutor(executor, 60)

        async def invoke(skill_name: str, script: str, args: list[str]) -> dict[str, Any]:
            result = await dispatcher.execute_script_async(
                None, available[skill_name], script, args
            )
            observations.append({"skill": skill_name, "args": args, "result": result})
            return result

        if "swe-editor" in available:
            result = await invoke(
                "swe-editor",
                "scripts/editor.py",
                ["view", "/workspace/example.py", "--view_range", "1", "3"],
            )
            assert "def example" in result["stdout"]
            assert "return 1" in result["stdout"]
            result = await invoke(
                "swe-editor",
                "scripts/editor.py",
                [
                    "str_replace",
                    "/workspace/example.py",
                    "--old_str",
                    "return 1",
                    "--new_str",
                    "return 2",
                ],
            )
            assert "return 2" in sandbox.read_fixture()
            before = sandbox.read_fixture()
            await invoke(
                "swe-editor",
                "scripts/editor.py",
                ["str_replace", "/workspace/example.py", "--old_str", " = 1", "--new_str", " = 9"],
            )
            assert sandbox.read_fixture() == before
            await invoke("swe-editor", "scripts/editor.py", ["undo_edit", "/workspace/example.py"])
            undo_worked = sandbox.read_fixture() == original
            checks = ["native_view", "native_replace", "nonunique_rejection"]
            limitations = (
                []
                if undo_worked
                else [
                    "Pinned native editor does not persist file history; undo_edit fails across CLI calls"
                ]
            )
        else:
            result = await invoke("agentless-read", "scripts/tools.py", ["tree"])
            assert "example.py" in result["stdout"]
            assert "test_example.py" not in result["stdout"]
            result = await invoke(
                "agentless-read", "scripts/tools.py", ["outline", "--path", "example.py"]
            )
            assert json.loads(result["stdout"])["functions"][0]["name"] == "example"
            result = await invoke(
                "agentless-read",
                "scripts/tools.py",
                ["context", "--path", "example.py", "--start", "1", "--end", "2"],
            )
            assert "2|    return 1" in result["stdout"]
            commands = [{"command": "str_replace", "old_str": "return 1", "new_str": "return 2"}]
            await invoke(
                "agentless-tools",
                "scripts/tools.py",
                ["apply", "--path", "example.py", "--commands", json.dumps(commands)],
            )
            assert "return 2" in sandbox.read_fixture()
            before = sandbox.read_fixture()
            commands[0].update(old_str="return 2", new_str="return (")
            result = await invoke(
                "agentless-tools",
                "scripts/tools.py",
                ["apply", "--path", "example.py", "--commands", json.dumps(commands)],
            )
            assert result["status"] == "error"
            assert sandbox.read_fixture() == before
            result = await invoke(
                "agentless-read",
                "scripts/tools.py",
                ["apply", "--path", "example.py", "--commands", json.dumps(commands)],
            )
            assert result["status"] == "error"
            assert sandbox.read_fixture() == before
            checks = [
                "native_tree",
                "native_ast_outline",
                "native_numbered_context",
                "native_patch_parser",
                "syntax_rejection_preserves_file",
                "readonly_stage_enforced",
            ]
            limitations = []
        write_json(
            output / "status.json",
            {
                "status": "passed",
                "candidate_sha256": tree_digest(candidate),
                "checks": checks,
                "quality_metric": "not_applicable; synthetic fixture only",
                "image": HEALTH_IMAGE,
                "known_limitations": limitations,
            },
            exclusive=True,
        )
    finally:
        write_json(output / "observations.json", observations)
        subprocess.run(["docker", "rm", "-f", container_id], check=False, capture_output=True)


def run_probe(candidate: Path, output: Path) -> None:
    asyncio.run(probe_tools(candidate, output))
