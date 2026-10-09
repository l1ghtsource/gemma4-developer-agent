import json
from pathlib import Path

import pytest

from gemma4_agent.evaluation.study_analysis import paired_results, summarize_study
from scripts.runtime.research_state import tree_digest


def test_paired_gain_preserves_losses_and_failed_tasks() -> None:
    original = {
        "a": {"repo": "one/repo", "resolved": True},
        "b": {"repo": "one/repo", "resolved": False},
        "c": {"repo": "two/repo", "resolved": False},
        "d": {"repo": "three/repo", "resolved": False},
    }
    changed = {k: dict(v) for k, v in original.items()}
    changed["a"]["resolved"] = False
    changed["b"]["resolved"] = True
    changed["c"]["resolved"] = True
    result = paired_results(changed, original, bootstrap_replicates=100)
    assert result["gained"] == ["b", "c"]
    assert result["lost"] == ["a"]
    assert result["net_passes"] == 1
    assert result["n"] == 4
    assert result["task_rate_difference"] == 0.25
    assert result["repo_macro_difference"] == pytest.approx(1 / 3)


def test_paired_comparison_rejects_a_favorable_subset() -> None:
    with pytest.raises(ValueError, match="exact same task IDs"):
        paired_results({"a": {"repo": "one", "resolved": True}}, {})


@pytest.mark.parametrize("replicates", [0, 1])
def test_empty_or_unmeasurable_pairing_is_rejected(replicates: int) -> None:
    with pytest.raises(ValueError, match="requires observations"):
        paired_results({}, {}, bootstrap_replicates=replicates)


@pytest.mark.parametrize("control_policy", [None, "virtual_l4_task_origin_v1"])
@pytest.mark.parametrize("runtime_change", [None, "sdk", "harness"])
def test_complete_comparison_requires_the_same_skill_clock(
    tmp_path: Path, control_policy: str | None, runtime_change: str | None
) -> None:
    runs = []
    for name, policy in (
        ("control240", control_policy),
        ("candidate", "virtual_l4_task_origin_v1"),
    ):
        run = tmp_path / name
        submission = run / "config/submission"
        submission.mkdir(parents=True)
        (submission / "agent.yaml").write_text("name: fixed\n")
        (run / "splits").mkdir()
        (run / "splits/eval_ids.txt").write_text("task\n")
        config: dict[str, int | str | None] = dict.fromkeys(
            (
                "max_model_len",
                "max_time_minutes",
                "max_tool_calls",
                "max_turns",
                "command_timeout_seconds",
            ),
            1,
        )
        config["skill_executor_clock"] = policy
        plan = {
            "method": "baseline",
            "variant": name,
            "candidate_sha256": tree_digest(submission),
            "dataset_sha256": "same",
            "development_cohort": {"purpose": "targeted_regression"},
            "effective_config": config,
        }
        if runtime_change and name == "candidate":
            plan["evaluation_sdk_sha256" if runtime_change == "sdk" else "harness"] = "changed"
        (run / "run.json").write_text(json.dumps(plan))
        (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
        (run / "per_task.jsonl").write_text(
            json.dumps(
                {
                    "instance_id": "task",
                    "repo": "one/repo",
                    "resolved": True,
                    "outcome": "pass",
                    "l4_clock_complete": True,
                    "phase1_l4_virtual_s": 100,
                }
            )
            + "\n"
        )
        runs.append(run)
    if runtime_change:
        with pytest.raises(ValueError, match=r"SDK differs|versions differ"):
            summarize_study(runs)
    elif control_policy is None:
        with pytest.raises(ValueError, match="skill-executor pacing differs"):
            summarize_study(runs)
    else:
        result = summarize_study(runs)
        assert result["comparisons"][1]["paired"]["net_passes"] == 0
