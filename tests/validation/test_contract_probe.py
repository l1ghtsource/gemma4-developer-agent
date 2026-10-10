import json
import subprocess
from pathlib import Path

import pytest

from gemma4_agent.evaluation.contract_probe import validate_contract_features
from gemma4_agent.harnesses.assets.caller_audit import audit_callers


@pytest.mark.parametrize("missing", [None, "context", "edit", "probe"])
def test_gate_checks_full_actual_skill_outputs_not_truncated_trace_summaries(
    tmp_path: Path, missing: str | None
) -> None:
    directory = tmp_path / "evaluator/traces"
    directory.mkdir(parents=True)
    results = {
        "context": {
            "path": "fixture_value.py",
            "definition": {"name": "answer"},
            "definition_source": "def answer(value=1):\n    return value",
            "other": "x" * 1500,
        },
        "edit": {"path": "fixture_value.py", "changed": True},
        "probe": {
            "status": "observed_assertion_transition",
            "base": {
                "exception_type": "AssertionError",
                "loaded_changed_python": ["fixture_value.py"],
            },
            "patched": {"exception_type": None, "loaded_changed_python": ["fixture_value.py"]},
            "changed_source_mutated_by_probe": False,
        },
    }
    steps = []
    for feature, result in results.items():
        if feature == missing:
            continue
        steps.append(
            {
                "tool_calls": [
                    {
                        "tool_call_id": feature,
                        "function_name": "run_skill_script",
                        "arguments": {
                            "skill_name": "contract-tools",
                            "file_path": f"scripts/{feature}.py",
                        },
                    }
                ],
                "observation": {
                    "content": json.dumps({"exit_code": 0, "stdout": json.dumps(result)})
                },
            }
        )
    (directory / "trace_fixture.json").write_text(json.dumps({"steps": steps}))
    if missing:
        with pytest.raises(ValueError, match="did not execute successfully"):
            validate_contract_features(tmp_path, list(results))
    else:
        validate_contract_features(tmp_path, list(results))
        assert json.loads((tmp_path / "contract_feature_integrity.json").read_text())["passed"]


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "no_audit",
        "no_mismatch",
        "no_correction",
        "reversed",
        "failed",
        "unrelated",
        "undo",
        "truncated",
    ],
)
def test_caller_gate_requires_actual_intermediate_finding_then_scanned_correction(
    tmp_path: Path, defect: str | None
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    helper = workspace / "fixture_value.py"
    caller = workspace / "fixture_caller.py"
    helper.write_text("def answer(value, *, legacy=False):\n    return value\n")
    caller.write_text(
        "from fixture_value import answer\ndef public_answer(value=2):\n    return answer(value, legacy=True)\n"
    )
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
    mismatch = audit_callers(workspace)
    caller.write_text(
        "from fixture_value import answer\ndef public_answer(value=2):\n    return answer(value)\n"
    )
    correction = audit_callers(workspace)
    if defect == "unrelated":
        mismatch["findings"][0]["path"] = "another_caller.py"
    elif defect == "undo":
        correction["signature_changes"] = []
    elif defect == "truncated":
        correction["scan_truncated"] = True
    payloads = [mismatch, correction]
    if defect == "no_audit":
        payloads = []
    elif defect == "no_mismatch":
        payloads = [correction]
    elif defect == "no_correction":
        payloads = [mismatch]
    elif defect == "reversed":
        payloads.reverse()
    steps = [
        {
            "tool_calls": [
                {
                    "tool_call_id": str(index),
                    "function_name": "run_skill_script",
                    "arguments": {
                        "skill_name": "contract-tools",
                        "file_path": "scripts/callers.py",
                    },
                }
            ],
            "observation": {
                "content": json.dumps(
                    {"exit_code": 1 if defect == "failed" else 0, "stdout": json.dumps(payload)}
                )
            },
        }
        for index, payload in enumerate(payloads)
    ]
    directory = tmp_path / "evaluator/traces"
    directory.mkdir(parents=True)
    (directory / "trace_fixture.json").write_text(json.dumps({"steps": steps}))
    if defect is None:
        validate_contract_features(tmp_path, ["callers"])
        assert json.loads((tmp_path / "contract_feature_integrity.json").read_text())["passed"]
    else:
        with pytest.raises(ValueError, match="did not execute successfully: callers"):
            validate_contract_features(tmp_path, ["callers"])
