import json
from pathlib import Path

import pytest

from gemma4_agent.evaluation.contract_probe import validate_contract_features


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
