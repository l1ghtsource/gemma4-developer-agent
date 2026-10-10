import json
from pathlib import Path

import pytest

from scripts.quality import check_project_docs as docs


@pytest.mark.parametrize(
    ("relative", "maintained"),
    [
        ("experiments/run/config/upstream/README.md", False),
        ("experiments/run/config/backend/tool.py", False),
        ("experiments/run/config/assets/server.py", False),
        ("experiments/run/config/model-tokenizer.json", False),
        ("experiments/run/config/submission/prompts/system.md", False),
        ("src/component/prompts/system.md", True),
        ("experiments/run/artifacts/task/trajectory.json", False),
        ("experiments/run/logs/task.txt", False),
        ("experiments/run/config/wrapper/src/solver.py", True),
        ("experiments/run/config/connector.json", True),
        ("experiments/run/config/src/._worker.py", False),
        ("experiments/run/run.json", True),
        ("experiments/run/experiment.md", True),
        ("src/component/README.md", True),
    ],
)
def test_raw_native_evidence_is_not_maintained_prose(
    tmp_path: Path, relative: str, maintained: bool
) -> None:
    assert docs.maintained_file(tmp_path / relative, tmp_path) == maintained


@pytest.mark.parametrize(
    ("run_type", "protocol", "valid"),
    [
        ("evaluation", "dev", True),
        ("training", "none", True),
        ("compatibility", "none", False),
        ("evaluation", "smoke", False),
        ("evaluation", "gold_all", False),
    ],
)
def test_experiment_index_excludes_technical_diagnostics(
    tmp_path: Path, run_type: str, protocol: str, valid: bool
) -> None:
    run = tmp_path / "experiments/run"
    run.mkdir(parents=True)
    (run / "run.json").write_text(
        json.dumps(
            {
                "run_type": run_type,
                "eval_protocol": protocol,
                "hypothesis": "Recovery improves resolution within the same budget",
                "single_change": "Add recovery after a failed test",
            }
        )
    )
    assert (not docs.experiment_errors(tmp_path)) == valid


@pytest.mark.parametrize("missing", ["run.json", "hypothesis", "single_change"])
def test_research_experiments_require_registration_and_an_idea(
    tmp_path: Path, missing: str
) -> None:
    run = tmp_path / "experiments/run"
    run.mkdir(parents=True)
    if missing != "run.json":
        record = {
            "run_type": "evaluation",
            "eval_protocol": "dev",
            "hypothesis": "Recovery improves resolution within the same budget",
            "single_change": "Add recovery after a failed test",
        }
        del record[missing]
        (run / "run.json").write_text(json.dumps(record))
    assert docs.experiment_errors(tmp_path)


@pytest.mark.parametrize(
    ("fragment", "valid"),
    [("repeat", True), ("repeat-1", True), ("example", False), ("missing", False)],
)
def test_anchors_require_real_headings_outside_code_blocks(
    tmp_path: Path, fragment: str, valid: bool
) -> None:
    target = tmp_path / "target.md"
    target.write_text("# Repeat\n## Repeat\n```markdown\n# Example\n```\n")
    source = tmp_path / "source.md"
    source.write_text(f"[section](target.md#{fragment})\n")
    assert (not docs.link_errors(source)) == valid


def test_local_navigation_decodes_paths_and_ignores_external_schemes(tmp_path: Path) -> None:
    target = tmp_path / "with spaces.md"
    target.write_text("# Details\n")
    source = tmp_path / "source.md"
    source.write_text(
        "[encoded](with%20spaces.md#details)\n"
        "[angle](<with spaces.md#details>)\n"
        "[email](mailto:someone@example.com)\n"
        "[web](https://example.com/page)\n"
        "```markdown\n[example](nonexistent.md)\n```\n"
    )
    assert docs.link_errors(source) == []
    source.write_text("[missing](nonexistent.md)\n")
    assert len(docs.link_errors(source)) == 1


def test_skill_resources_must_be_reachable_from_the_entrypoint(tmp_path: Path) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("[phase](phase.md)\n")
    (skill / "phase.md").write_text("[prompt](prompt.md)\n[back](SKILL.md)\n")
    (skill / "prompt.md").write_text("# Prompt\n")
    orphan = skill / "orphan.md"
    orphan.write_text("# Orphan\n")
    assert docs.unreachable_resources(skill) == [orphan]
    (skill / "phase.md").write_text("[prompt](prompt.md)\n[extra](orphan.md)\n")
    assert docs.unreachable_resources(skill) == []


def test_config_snapshot_links_keep_the_original_source_base(tmp_path: Path) -> None:
    reference = tmp_path / "skills/playbook/reference.md"
    reference.parent.mkdir(parents=True)
    reference.write_text("# Reference\n")
    original = reference.parent / "SKILL.md"
    original.write_text("[reference](reference.md)\n")
    frozen = tmp_path / "experiments/run/config/skills/playbook/SKILL.md"
    frozen.parent.mkdir(parents=True)
    frozen.write_text(original.read_text())
    assert docs.link_source(frozen, tmp_path) == original
    assert docs.link_errors(frozen, source=docs.link_source(frozen, tmp_path)) == []


def test_nested_source_snapshot_links_keep_repository_layout(tmp_path: Path) -> None:
    original = tmp_path / "src/pkg/README.md"
    original.parent.mkdir(parents=True)
    original.write_text("Component documentation\n")
    frozen = tmp_path / "experiments/run/config/source/src/pkg/README.md"
    assert docs.link_source(frozen, tmp_path) == original


def test_registered_analysis_source_keeps_original_link_targets(tmp_path: Path) -> None:
    original = tmp_path / "src/pkg/README.md"
    frozen = tmp_path / "experiments/run/registrations/audit-v2/source/src/pkg/README.md"
    assert docs.link_source(frozen, tmp_path) == original
    registration = tmp_path / "experiments/run/registrations/audit-v2/README.md"
    assert docs.link_source(registration, tmp_path) == registration


def test_experiment_template_links_work_before_and_after_copy(tmp_path: Path) -> None:
    reference = tmp_path / "skills/playbook/contract.md"
    reference.parent.mkdir(parents=True)
    reference.write_text("# Contract\n")
    template = reference.parent / "template.md"
    template.write_text("[contract](../../skills/playbook/contract.md)\n")
    report = tmp_path / "experiments/run/experiment.md"
    report.parent.mkdir(parents=True)
    report.write_text(template.read_text())
    assert docs.link_errors(template) == []
    assert docs.link_errors(report) == []


@pytest.fixture
def discussion_root(tmp_path: Path) -> Path:
    about = tmp_path / "about_task"
    snapshot = about / "discussions_snapshot/dated"
    topic = snapshot / "1"
    topic.mkdir(parents=True)
    (topic / "topic.json").write_text("{}\n")
    (topic / "comments.json").write_text("[]\n")
    record = {
        "topic_sha256": docs.digest(topic / "topic.json"),
        "comments_sha256": docs.digest(topic / "comments.json"),
        "pagination_exhausted": True,
        "body_present": True,
        "error": None,
        "unique_comment_count": 0,
    }
    (topic / "fetch.json").write_text(json.dumps(record))
    inventory = json.dumps([{"id": 1}])
    (snapshot / "index.json").write_text(inventory)
    (about / "discussions_index.json").write_text(inventory)
    (about / "discussions_index.md").write_text(
        "[manifest](discussions_snapshot/dated/manifest.json)\n"
        "[body](discussions_snapshot/dated/1/topic.json)\n"
    )
    coverage = {
        "complete_api_visible_snapshot": True,
        "inventory_stable": True,
        "missing_topic_ids": [],
        "failed_topic_ids": [],
        "empty_body_topic_ids": [],
        "comment_count_mismatch_ids": [],
        "index_sha256": docs.digest(snapshot / "index.json"),
        "api_visible_topics": 1,
        "fetched_topics": 1,
        "topics": {"1": record},
        "unique_comments": 0,
    }
    (snapshot / "manifest.json").write_text(json.dumps(coverage))
    return tmp_path


@pytest.mark.parametrize("lookup", ["json", "markdown"])
def test_discussion_lookup_cannot_silently_drift_from_the_snapshot(
    discussion_root: Path, lookup: str
) -> None:
    assert docs.discussion_errors(discussion_root)[0] == []
    if lookup == "json":
        (discussion_root / "about_task/discussions_index.json").write_text("[]\n")
    else:
        (discussion_root / "about_task/discussions_index.md").write_text(
            "[manifest](discussions_snapshot/dated/manifest.json)\n"
        )
    errors, _ = docs.discussion_errors(discussion_root)
    assert errors


def test_discussion_completeness_requires_exhausted_topic_pagination(discussion_root: Path) -> None:
    snapshot = discussion_root / "about_task/discussions_snapshot/dated"
    manifest = snapshot / "manifest.json"
    coverage = json.loads(manifest.read_text())
    record = coverage["topics"]["1"]
    record["pagination_exhausted"] = False
    manifest.write_text(json.dumps(coverage))
    (snapshot / "1/fetch.json").write_text(json.dumps(record))
    errors, _ = docs.discussion_errors(discussion_root)
    assert any("Discussion topic incomplete" in error for error in errors)
