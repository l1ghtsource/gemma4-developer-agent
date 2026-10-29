import asyncio
import json

import pytest

from gemma4_agent.task_curation import runner
from gemma4_agent.task_curation.contracts import identity, sha_file
from gemma4_agent.task_curation.patches import validated_test_patch
from gemma4_agent.task_curation.repository import RepositoryView
from gemma4_agent.task_curation.repository_direct import direct_dispatch, direct_initial
from gemma4_agent.task_curation.repository_session import RepositoryLimits
from tests.task_curation.test_repository import archive as archive
from tests.task_curation.test_repository_flow import GOOD, POLICIES, TEST, action, read
from tests.task_curation.test_repository_flow import native as native
from tests.task_curation.test_repository_flow import repository_entry as repository_entry


def direct(entry, tmp_path, config, *, rounds=1):
    return asyncio.run(
        runner.curate_one(entry, tmp_path / "out", config, POLICIES, rounds, "repository_review_v2")
    )


def ready(scripts, version=0):
    for kind in ("test_review", "reference_review"):
        scripts[f"{kind}-{version}"] = [[action("submit_review", **GOOD)]]


def test_original_with_large_complete_test_needs_only_two_answers(
    repository_entry, tmp_path, config, native
):
    scripts, bodies, _, _ = native
    text = "# Full source beyond old 24000-character read page\r\n" * 600
    text += 'from label import label\n\ndef test_label():\n    assert label() == "ok"\n'
    repository_entry["task"]["test_patch"] = validated_test_patch({TEST: text}, {})
    before = identity(repository_entry)
    ready(scripts)
    result = direct(repository_entry, tmp_path, config)
    assert result["status"] == "accepted_original"
    assert result["final_task"] == repository_entry["task"]
    assert identity(repository_entry) == before
    assert result["repository_limits"] is None
    assert result["cost"]["requests"] == result["cost"]["known_costed"] == 2
    assert result["cost"]["completion_tokens"] == 40
    assert result["cost"]["reported_reasoning_tokens_included_in_completion"] == 10
    initial = json.loads(bodies[0][1]["messages"][1]["content"])
    assert "remaining_model_calls" not in initial
    sources = {(s["version"], s["path"]): s for s in initial["supplied_sources"]}
    assert sources["current", TEST]["content"] == text
    assert sources["current", TEST]["next_offset"] is None
    assert sources["base", "label.py"]["content"] == "def label():\n    return None\n"
    assert "PRIVATE_REFERENCE" not in json.dumps(bodies[0])
    assert "PRIVATE_REFERENCE" in json.dumps(bodies[1])
    assert TEST not in json.dumps(bodies[1])
    assert not list((tmp_path / "out").glob("repair*"))
    for _, body in bodies:
        assert body["max_tokens"] == 65536
        assert body["chat_template_kwargs"]["thinking"] is True


def test_long_lookup_can_finish_beyond_both_historical_caps(
    repository_entry, tmp_path, config, native
):
    scripts, bodies, _, _ = native
    ready(scripts)
    # Deliberately exceed even v1's maximum configurable 32 turns / 128 tools.
    scripts["test_review-0"] = [
        [action("list_files", prefix=f"fixture_{turn}_{i}") for i in range(4)] for turn in range(34)
    ] + [[action("submit_review", **GOOD)]]
    result = direct(repository_entry, tmp_path, config)
    assert result["status"] == "accepted_original"
    assert len(bodies) == result["cost"]["known_costed"] == 36
    session = json.loads((tmp_path / "out/test_review-0-session.json").read_text())
    assert session["tool_calls"] == 137
    assert "exact native reasoning" in json.dumps(bodies[-2])


def test_specific_fixture_lookup_remains_available(repository_entry, tmp_path, config, native):
    scripts, bodies, _, _ = native
    ready(scripts)
    scripts["test_review-0"] = [
        [action("search_text", query="expected_label")],
        [read("tests/conftest.py")],
        [action("submit_review", **GOOD)],
    ]
    result = direct(repository_entry, tmp_path, config)
    assert result["status"] == "accepted_original"
    assert "def expected_label" in json.dumps(bodies[2])
    assert result["cost"]["requests"] == 4


def test_whole_read_default_exact_unicode_and_explicit_character_slice(archive):
    text = "αβ\r\n" * 7000
    view = RepositoryView(archive([("x.py", text)]), {}, label="candidate-tests")
    full = direct_dispatch(view, "read_file", {"path": "x.py"})
    assert full["content"] == text
    assert full["next_offset"] is None
    assert view.fully_read("current", "x.py")
    part = direct_dispatch(view, "read_file", {"path": "x.py", "offset": 2, "limit": 7})
    assert part["content"] == text[2:9]
    assert part["next_offset"] == 9
    assert not direct_dispatch(view, "read_file", {"path": "../secret"})["ok"]
    assert not direct_dispatch(view, "read_file", {"path": "x.py", "limit": 0})["ok"]


def test_preload_cannot_expose_hidden_files_and_deduplicates_sources(archive):
    snapshot = archive([("x.py", "base"), ("test_x.py", "hidden test")])
    view = RepositoryView(snapshot, {"x.py": "fixed"}, label="reference", hide_tests=True)
    initial = direct_initial(view, {}, [("base", "x.py"), ("base", "x.py"), ("current", "x.py")])
    assert [x["content"] for x in initial["supplied_sources"]] == ["base", "fixed"]
    with pytest.raises(ValueError, match="not available"):
        direct_initial(view, {}, [("base", "test_x.py")])


def test_one_repair_has_fresh_reviews_and_preserves_original_assessment(
    repository_entry, tmp_path, config, native
):
    scripts, bodies, _, _ = native
    before = identity(repository_entry)
    ready(scripts)
    scripts["test_review-0"] = [
        [action("submit_review", problems=["OLD_FINDING"], missing_context=[])]
    ]
    scripts["repair-1"] = [
        [
            action(
                "submit_repair",
                explanation="OLD_RATIONALE",
                possible=True,
                issue_replacement=None,
                test_edits=[
                    {
                        "reason": "Check return value",
                        "path": TEST,
                        "start_line": 4,
                        "end_line": 4,
                        "new_lines": ['    assert label() == "ok"'],
                    }
                ],
            )
        ]
    ]
    ready(scripts, 1)
    result = direct(repository_entry, tmp_path, config)
    assert result["status"] == "accepted_repaired"
    assert result["cost"]["requests"] == 5
    assert identity(repository_entry) == before
    assert result["versions"][0]["reviews"]["test_review"]["problems"] == ["OLD_FINDING"]
    assert result["final_task"]["patch"] == repository_entry["task"]["patch"]
    assert "FAIL_TO_PASS" not in result["final_task"]
    assert result["original_transition_labels"]["FAIL_TO_PASS"] == ["historical"]
    fresh = json.dumps([b for s, b in bodies if s in ("test_review-1", "reference_review-1")])
    assert "OLD_FINDING" not in fresh
    assert "OLD_RATIONALE" not in fresh
    assert (tmp_path / "out/repair-static-1.json").is_file()
    assert json.loads((tmp_path / "out/candidate-0.json").read_text()) == repository_entry["task"]


@pytest.mark.parametrize("failure", ["context", "length", "timeout"])
def test_unfinished_reference_preserves_completed_original_review_without_acceptance(
    repository_entry, tmp_path, config, native, failure
):
    scripts, bodies, failures, counts = native
    ready(scripts)
    if failure == "context":
        counts["reference_review-0"] = 120000
    else:
        failures["reference_review-0"] = failure
    result = direct(repository_entry, tmp_path, config)
    assert result["status"] == (
        "review_budget_exhausted" if failure == "context" else "technical_failure"
    )
    assert result["versions"][0]["reviews"] == {"test_review": GOOD}
    assert not result["judge_passed"]
    assert "final_task" not in result
    assert result["cost"]["requests"] == (1 if failure == "context" else 2)
    assert result["cost"]["unknown"] == (1 if failure == "timeout" else 0)
    assert len(bodies) == (1 if failure == "context" else 2)
    assert not list((tmp_path / "out").glob("repair*"))


def test_external_unknown_requires_search_and_is_not_repaired(
    repository_entry, tmp_path, config, native
):
    scripts, _, _, _ = native
    ready(scripts)
    missing = {"problems": [], "missing_context": ["Required external contract unavailable"]}
    scripts["test_review-0"] = [
        [action("submit_review", **missing)],
        [action("search_text", query="external contract")],
        [action("submit_review", **missing)],
    ]
    result = direct(repository_entry, tmp_path, config)
    assert result["status"] == "needs_external_context"
    assert "final_task" not in result
    assert not list((tmp_path / "out").glob("repair*"))


@pytest.mark.parametrize("bad", ["bounds", "syntax", "global"])
def test_failed_repair_retains_original_and_costs(repository_entry, tmp_path, config, native, bad):
    scripts, _, _, _ = native
    ready(scripts)
    scripts["test_review-0"] = [
        [action("submit_review", problems=["Invalid assertion"], missing_context=[])]
    ]
    scripts["repair-1"] = [
        [
            action(
                "submit_repair",
                explanation="Repair",
                possible=True,
                issue_replacement=None,
                test_edits=[
                    {
                        "reason": "Fix assertion",
                        "path": TEST,
                        "start_line": 99 if bad == "bounds" else 4,
                        "end_line": 99 if bad == "bounds" else 4,
                        "new_lines": [
                            "    assert (" if bad == "syntax" else "    assert undefined_name"
                        ],
                    }
                ],
            )
        ]
    ]
    result = direct(repository_entry, tmp_path, config)
    assert result["status"] == "technical_failure"
    assert result["cost"]["known_costed"] == 3
    assert result["versions"][0]["reviews"]["test_review"]["problems"] == ["Invalid assertion"]
    assert json.loads((tmp_path / "out/candidate-0.json").read_text()) == repository_entry["task"]
    assert "final_task" not in result
    assert not (tmp_path / "out/candidate-1.json").exists()


@pytest.mark.parametrize("protocol", ["repository_review_v2", "repository_review_v3"])
@pytest.mark.parametrize("case", ["valid", "limits", "global", "missing", "rounds"])
def test_registered_route_requires_explicit_uncapped_configuration(
    repository_entry, tmp_path, config, native, case, protocol
):
    scripts, bodies, _, _ = native
    ready(scripts)
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text(json.dumps(repository_entry) + "\n")
    config_path = tmp_path / "config.json"
    config_path.write_text(config.model_dump_json())
    registration = {
        "scope": "task_issue_test_curation_v1",
        "protocol": protocol,
        "output": str(tmp_path / "cli-out"),
        "candidates": str(candidates),
        "config": str(config_path),
        "task_ids": [repository_entry["task_id"]],
        "workers": 1,
        "repair_rounds": 1,
        "repository_limits": None,
        "max_model_requests": None,
        "input_hashes": {
            str(candidates): sha_file(candidates),
            str(config_path): sha_file(config_path),
        },
    }
    if case == "limits":
        registration["repository_limits"] = RepositoryLimits().model_dump()
    if case == "global":
        registration["max_model_requests"] = 24
    if case == "missing":
        del registration["max_model_requests"]
    if case == "rounds":
        registration["repair_rounds"] = 2
    for kind, policy in POLICIES.items():
        if protocol == "repository_review_v3" and kind == "reference_review":
            continue
        p = tmp_path / f"{kind}.md"
        p.write_text(policy)
        registration[kind + "_policy"] = str(p)
    p = tmp_path / "registration.json"
    p.write_text(json.dumps(registration))
    if case == "valid":
        result = asyncio.run(runner.run(p))
        assert result["counts"] == {"accepted_original": 1}
        assert result["cost"]["requests"] == (1 if protocol == "repository_review_v3" else 2)
        assert result["all_inputs_unchanged"]
    else:
        with pytest.raises(ValueError, match="explicit null"):
            asyncio.run(runner.run(p))
        assert not bodies
