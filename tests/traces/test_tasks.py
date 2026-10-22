import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.tasks import (
    SAMPLE_SALT,
    TaskRecord,
    campaign_repositories,
    excluded_repositories,
    new_definitions,
    node_ids,
    organizer_row,
    read_tasks,
    rejection_reason,
    sample_rank,
    select_tasks,
    unguessable_names,
    write_tasks,
)
from tests.traces.conftest import build_task


def make_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "instance_id": "wtforms__wtforms-614",
        "repo": "wtforms/wtforms",
        "base_commit": "a" * 40,
        "problem_statement": "Flags should return None.",
        "patch": "+x = None\n",
        "test_patch": "",
        "created_at": "2020-05-31 15:27:12",
        "image_name": "docker.io/swerebenchv2/wtforms-wtforms:614-848d28d",
        "language": "python",
        "license": "BSD-3-Clause",
        "interface": "",
        "FAIL_TO_PASS": ["tests/test_fields.py::test_a"],
        "PASS_TO_PASS": [],
        "install_config": {"test_cmd": "pytest -rA", "log_parser": "parse_log_pytest"},
        "meta": {
            "llm_metadata": {
                "detected_issues": {"B1": False, "B2": False},
                "intent_completeness": "complete",
                "test_alignment_issues": [],
            }
        },
    }
    row.update(overrides)
    return row


def test_eligible_row_has_no_rejection() -> None:
    assert rejection_reason(make_row(), set()) is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"language": "js"}, "not_python_pytest"),
        (
            {"install_config": {"test_cmd": "go test", "log_parser": "parse_log_go"}},
            "not_python_pytest",
        ),
        ({"license": "GPL-3.0"}, "license"),
        ({"license": "custom-check-github"}, "license"),
        ({"repo": "fastapi/fastapi"}, "excluded_repository"),
        ({"repo": "schemathesis/schemathesis"}, "excluded_repository"),
        ({"FAIL_TO_PASS": []}, "quality"),
        (
            {
                "meta": {
                    "llm_metadata": {
                        "detected_issues": {"B1": True},
                        "intent_completeness": "complete",
                        "test_alignment_issues": [],
                    }
                }
            },
            "quality",
        ),
        (
            {
                "meta": {
                    "llm_metadata": {
                        "detected_issues": {},
                        "intent_completeness": "partial",
                        "test_alignment_issues": [],
                    }
                }
            },
            "quality",
        ),
    ],
)
def test_rejection_reasons(overrides: dict[str, Any], reason: str) -> None:
    excluded = {"schemathesis/schemathesis"}
    assert rejection_reason(make_row(**overrides), excluded) == reason


def test_names_missing_from_the_issue_are_rejected() -> None:
    row = make_row(
        interface="Method: Widget.render_flag(self)\nLocation: wtforms/widgets.py",
        patch="+    def render_flag(self):\n+        return None\n",
    )
    assert rejection_reason(row, set()) == "unguessable_names"
    named = make_row(
        interface=row["interface"],
        patch=row["patch"],
        problem_statement="Add Widget.render_flag returning None.",
    )
    assert rejection_reason(named, set()) is None


def test_private_and_existing_names_are_not_required(make_task: Callable[..., TaskRecord]) -> None:
    task = make_task(
        interface="Method: Flags.__getattr__(self, name)\nFunction: helper()",
        patch="+    def __getattr__(self, name):\n-def helper():\n+def helper():\n",
    )
    assert unguessable_names(task) == set()


def test_selection_caps_each_repository_and_is_deterministic() -> None:
    rows = [make_row(instance_id=f"a__a-{i}", repo="a/a") for i in range(5)]
    rows += [make_row(instance_id=f"b__b-{i}", repo="b/b") for i in range(2)]
    first, funnel = select_tasks(rows, set(), size=10, per_repo=3)
    second, _ = select_tasks(list(reversed(rows)), set(), size=10, per_repo=3)
    assert [task.instance_id for task in first] == [task.instance_id for task in second]
    assert sum(task.repo == "a/a" for task in first) == 3
    assert funnel == {"input": 7, "eligible": 7, "selected": 5}
    limited, _ = select_tasks(rows, set(), size=2, per_repo=3)
    assert len(limited) == 2


def test_selection_can_target_ids() -> None:
    rows = [make_row(instance_id="x__x-1", repo="x/x"), make_row(instance_id="y__y-1", repo="y/y")]
    tasks, funnel = select_tasks(rows, set(), only=frozenset({"y__y-1"}))
    assert [task.instance_id for task in tasks] == ["y__y-1"]
    assert funnel["input"] == 1


def test_node_ids_accepts_lists_and_python_list_strings() -> None:
    assert node_ids("['t.py::a', 't.py::b']") == ("t.py::a", "t.py::b")
    assert node_ids(["t.py::a"]) == ("t.py::a",)
    assert node_ids(None) == ()


def test_organizer_row_hides_the_solution(make_task: Callable[..., TaskRecord]) -> None:
    row = organizer_row(make_task())
    assert row["patch"] == row["test_patch"] == row["hints_text"] == ""
    assert row["problem_statement"].startswith("Flags should")


def test_organizer_row_carries_only_a_hint_as_hints_text(
    make_task: Callable[..., TaskRecord],
) -> None:
    task = make_task()
    row = organizer_row(task, "Look at how missing keys are handled.")
    assert row["hints_text"] == "Look at how missing keys are handled."
    assert row == {**organizer_row(task), "hints_text": row["hints_text"]}
    assert row["patch"] == row["test_patch"] == ""


def test_tasks_round_trip(tmp_path: Path, make_task: Callable[..., TaskRecord]) -> None:
    task = make_task()
    write_tasks(tmp_path / "tasks.jsonl", [task])
    assert read_tasks(tmp_path / "tasks.jsonl") == {task.instance_id: task}
    assert task.repo_dir == "/wtforms"


def test_excluded_repositories_read_the_cv2_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"metadata": [{"repo": "a/a"}, {"repo": "b/b"}]}))
    assert excluded_repositories(manifest) == {"a/a", "b/b"}


def test_new_definitions_ignores_blank_lines() -> None:
    patch = "+def new_helper():\n+    return 1\n+\n def existing():\n     pass\n"
    assert new_definitions(patch) == {"new_helper"}


def test_new_definitions_with_removed_blank_line_and_new_def() -> None:
    patch = "-\n+def brand_new():\n+    pass\n"
    assert new_definitions(patch) == {"brand_new"}


def test_repository_exclusion_is_case_insensitive() -> None:
    row = make_row(repo="TEXTUALIZE/Rich")
    assert rejection_reason(row, set()) == "excluded_repository"


def test_case_insensitive_excluded_repos_set() -> None:
    row = make_row(repo="MyOrg/MyRepo")
    excluded = {"myorg/myrepo"}
    assert rejection_reason(row, excluded) == "excluded_repository"


@pytest.mark.parametrize(
    ("repo", "excluded"),
    [
        ("altair-viz/altair", {"vega/altair"}),
        ("RaRe-Technologies/smart_open", {"piskvorky/smart_open"}),
        ("timothycrosley/isort", {"PyCQA/isort"}),
        ("someone/Requests", set()),
        ("fork/httpx", set()),
    ],
)
def test_held_out_repositories_are_excluded_under_any_owner(repo: str, excluded: set[str]) -> None:
    assert rejection_reason(make_row(repo=repo), excluded) == "excluded_repository"


def test_repositories_with_other_names_stay_eligible() -> None:
    assert rejection_reason(make_row(repo="vega/altair-tiles"), {"vega/altair"}) is None


def test_a_salt_changes_the_sample_order() -> None:
    assert sample_rank("a") != sample_rank("a", "lora-signal-heldout-v1")
    assert sample_rank("a") == sample_rank("a", SAMPLE_SALT)


def test_the_salt_decides_which_tasks_are_sampled() -> None:
    rows = [make_row(instance_id=f"a__a-{i}", repo=f"o{i}/a{i}") for i in range(20)]
    pilot, _ = select_tasks(rows, set(), size=5)
    heldout, _ = select_tasks(rows, set(), size=5, salt="lora-signal-heldout-v1")
    assert [task.instance_id for task in pilot] != [task.instance_id for task in heldout]
    expected = sorted(
        (row["instance_id"] for row in rows),
        key=lambda item: sample_rank(item, "lora-signal-heldout-v1"),
    )[:5]
    assert [task.instance_id for task in heldout] == expected


def test_repositories_of_an_earlier_campaign_are_excluded_by_name() -> None:
    rows = [
        make_row(instance_id="x__lib-1", repo="x/lib"),
        make_row(instance_id="y__other-1", repo="new-owner/other"),
        make_row(instance_id="z__keep-1", repo="z/keep"),
    ]
    tasks, funnel = select_tasks(rows, set(), size=10, excluded_names=frozenset({"lib", "other"}))
    assert [task.instance_id for task in tasks] == ["z__keep-1"]
    assert funnel["seen_repository"] == 2


def test_campaign_repositories_are_owner_insensitive_names(tmp_path: Path) -> None:
    write_tasks(
        tmp_path / "tasks.jsonl",
        [build_task(repo="Owner/Lib"), build_task(instance_id="b__c-1", repo="b/c")],
    )
    assert campaign_repositories(tmp_path / "tasks.jsonl") == frozenset({"lib", "c"})
