import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from gemma4_agent.harnesses.contract_systems import FEATURES, build_contract_system
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS
from scripts.runtime.research_state import tree_digest, tree_hashes


@pytest.fixture
def parent(tmp_path: Path) -> Path:
    run = tmp_path / "parent"
    source = run / "config/submission"
    (source / "prompts").mkdir(parents=True)
    (source / "configs").mkdir()
    (source / "agent.yaml").write_text("name: repair\n")
    (source / "prompts/system.md").write_text("Original baseline\n")
    (source / "configs/sampling.yaml").write_text("temperature: 0.2\nmax_output_tokens: 8192\n")
    (source / "eval_config.yaml").write_text(
        yaml.safe_dump({"evaluation": EVALUATION_BUDGETS["six-minute"]})
    )
    metadata = {
        "method": "baseline",
        "variant": "control360",
        "eval_protocol": "external_dev",
        "candidate_sha256": tree_digest(source),
        "sampling": {"max_output_tokens": 8192},
    }
    (run / "run.json").write_text(json.dumps(metadata))
    (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
    (source.parent / "candidate_source.json").write_text(json.dumps(metadata))
    return run


@pytest.mark.parametrize("mode", FEATURES)
def test_frozen_components_keep_sampling_caps_and_only_package_declared_mechanisms(
    parent: Path, mode: str
) -> None:
    before = tree_hashes(parent)
    result = build_contract_system(parent, parent.parent / mode, mode, mode=mode)
    assert tree_hashes(parent) == before
    original = parent / "config/submission"
    for name in ("configs/sampling.yaml", "eval_config.yaml"):
        assert (result / name).read_bytes() == (original / name).read_bytes()
    fields = {k.value: v for k, v in yaml.compose((result / "agent.yaml").read_text()).value}
    tools = {x.value for x in fields["tools"].value}
    assert ("read_file" in tools) == ("context" not in FEATURES[mode])
    assert ("edit_file" in tools) == ("edit" not in FEATURES[mode])
    assert "submit_patch" in tools
    prompt = (result / "prompts/system.md").read_text()
    assert "{problem_description}" not in prompt
    assert "guessed edit" in prompt
    assert "patch_size is positive" in prompt
    scripts = {p.stem for p in (result / "skills/contract-tools/scripts").glob("*.py")}
    assert scripts == set(FEATURES[mode])
    for script in (result / "skills/contract-tools/scripts").glob("*.py"):
        compile(script.read_text(), str(script), "exec")
    metadata = json.loads((result.parent / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(result)
    assert metadata["compatibility_requirements"]["contract_features"] == list(FEATURES[mode])


def test_packaged_probe_worker_does_not_dispatch_main_again(parent: Path) -> None:
    result = build_contract_system(parent, parent.parent / "probe", "probe", mode="probe")
    workspace = result.parent / "workspace"
    workspace.mkdir()
    source = workspace / "api.py"
    source.write_text("def answer():\n    return 2\n")
    payload = workspace / "payload.json"
    payload.write_text(
        json.dumps(
            {
                "root": str(workspace),
                "sources": {str(source): source.read_text()},
                "script": "from api import answer\nassert answer() == 2\n",
            }
        )
    )
    output = workspace / "result.json"
    import sys

    completed = subprocess.run(
        [
            sys.executable,
            str(result / "skills/contract-tools/scripts/probe.py"),
            "--worker",
            str(payload),
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(output.read_text())["exception_type"] is None


def test_packaged_caller_script_detects_stale_caller_and_retains_sampling(parent: Path) -> None:
    result = build_contract_system(parent, parent.parent / "callers", "callers", mode="callers")
    workspace = result.parent / "workspace"
    workspace.mkdir()
    helper = workspace / "api.py"
    caller = workspace / "caller.py"
    helper.write_text("def answer(value, *, legacy=False):\n    return value\n")
    caller.write_text("from api import answer\ndef invoke():\n    return answer(2, legacy=True)\n")
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(["git", "add", "."], cwd=workspace, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "base",
        ],
        cwd=workspace,
        check=True,
    )
    helper.write_text("def answer(value):\n    return value\n")
    script = result / "skills/contract-tools/scripts/callers.py"

    def invoke() -> dict:
        before = {path: path.read_bytes() for path in workspace.glob("*.py")}
        completed = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, check=True
        )
        assert before == {path: path.read_bytes() for path in workspace.glob("*.py")}
        return json.loads(completed.stdout)

    assert invoke()["findings"][0]["errors"] == ["unexpected keyword: legacy"]
    caller.write_text("from api import answer\ndef invoke():\n    return answer(2)\n")
    assert invoke()["total_findings"] == 0
    metadata = json.loads((result.parent / "candidate_source.json").read_text())
    assert "only the permitted caller-audit" in metadata["single_change"]
    assert metadata["compatibility_requirements"]["contract_features"] == ["callers"]


@pytest.mark.parametrize("defect", ["mutated", "partial", "protected", "budget"])
def test_ineligible_parent_is_rejected_without_output(parent: Path, defect: str) -> None:
    if defect == "mutated":
        (parent / "config/submission/agent.yaml").write_text("changed")
    elif defect == "partial":
        (parent / "metrics.json").write_text('{"status":"running"}')
    else:
        plan = json.loads((parent / "run.json").read_text())
        if defect == "protected":
            plan["eval_protocol"] = "external_blind"
        else:
            (parent / "config/submission/eval_config.yaml").write_text("evaluation: {}\n")
            plan["candidate_sha256"] = tree_digest(parent / "config/submission")
        (parent / "run.json").write_text(json.dumps(plan))
    output = parent.parent / "new"
    with pytest.raises(
        ValueError, match=r"package changed|complete run|development feedback|root six-minute"
    ):
        build_contract_system(parent, output, "new", mode="combined")
    assert not output.exists()
