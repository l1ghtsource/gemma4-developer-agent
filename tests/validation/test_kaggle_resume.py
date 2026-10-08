import hashlib
import json
from pathlib import Path

import pytest

from gemma4_agent.evaluation.kaggle_resume import continuation_parser, prepare_continuation
from scripts.runtime.research_state import tree_digest, tree_hashes


@pytest.fixture
def stopped_pool(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    root = tmp_path
    split = root / "experiments/_splits/cv_v2"
    split.mkdir(parents=True)
    (split / "external_dev_ids.txt").write_text("failed\ninterrupted\nunstarted\n")
    run = root / "experiments/run"
    (run / "config/submission").mkdir(parents=True)
    (run / "config/submission/agent.yaml").write_text("frozen agent")
    (run / "splits").mkdir()
    (run / "splits/eval_ids.txt").write_text((split / "external_dev_ids.txt").read_text())
    uv = root / "uv"
    uv.write_text("pinned binary")
    plan = {
        "schema_version": "experiment_v2",
        "split_id": "cv_v2",
        "harness": {},
        "sandbox_uv": {"path": str(uv), "sha256": hashlib.sha256(uv.read_bytes()).hexdigest()},
        "input_hashes": {"config/" + p: h for p, h in tree_hashes(run / "config").items()}
        | {"splits/" + p: h for p, h in tree_hashes(run / "splits").items()},
        "candidate_sha256": tree_digest(run / "config/submission"),
    }
    (run / "run.json").write_text(json.dumps(plan))
    (run / "metrics.json").write_text(json.dumps({"status": "aborted"}))
    (run / "artifacts/failed").mkdir(parents=True)
    (run / "artifacts/failed/observation.json").write_text(
        json.dumps({"instance_id": "failed", "seed": None, "replicate_id": 0, "resolved": False})
    )
    (run / "artifacts/interrupted").mkdir()
    (run / "artifacts/interrupted/http_requests.jsonl").write_text("incomplete attempt")
    (run / "logs").mkdir()
    (run / "logs/interrupted.log").write_text("worker interrupted")
    previous, diagnostic = root / "previous", root / "resume"
    previous.mkdir()
    diagnostic.mkdir()
    (previous / "pool.json").write_text(json.dumps({"pid": 99999999, "experiments": [str(run)]}))
    return root, run, previous, diagnostic


def test_continuation_keeps_failures_and_preserves_interrupted_evidence(
    stopped_pool: tuple[Path, Path, Path, Path],
) -> None:
    root, run, previous, diagnostic = stopped_pool
    original = (run / "run.json").read_bytes()
    failed = (run / "artifacts/failed/observation.json").read_bytes()
    runs, ids = prepare_continuation(root, previous, diagnostic)
    assert runs == [run]
    assert ids == ["failed", "interrupted", "unstarted"]
    assert (run / "run.json").read_bytes() == original
    assert (run / "artifacts/failed/observation.json").read_bytes() == failed
    assert not (run / "artifacts/interrupted/http_requests.jsonl").exists()
    retained = run / "artifacts/.interrupted" / diagnostic.name / "interrupted"
    assert (retained / "http_requests.jsonl").read_text() == "incomplete attempt"
    assert (retained / "worker-process.log").read_text() == "worker interrupted"
    journal = json.loads((diagnostic / "continuation.json").read_text())["runs"][run.name]
    assert list(journal["preserved_observation_sha256"]) == ["failed"]
    assert journal["interrupted_task_ids"] == ["interrupted"]


def test_changed_inputs_are_rejected_before_any_retry(
    stopped_pool: tuple[Path, Path, Path, Path],
) -> None:
    root, run, previous, diagnostic = stopped_pool
    (run / "config/submission/agent.yaml").write_text("changed agent")
    with pytest.raises(ValueError, match="Frozen execution inputs changed"):
        prepare_continuation(root, previous, diagnostic)
    assert (run / "artifacts/interrupted/http_requests.jsonl").exists()


def test_live_campaign_cannot_be_resumed(
    stopped_pool: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, previous, diagnostic = stopped_pool
    monkeypatch.setattr("gemma4_agent.evaluation.kaggle_resume.os.kill", lambda pid, sig: None)
    with pytest.raises(ValueError, match="still alive"):
        prepare_continuation(root, previous, diagnostic)


def test_continuation_preserves_parser_bytes_and_rejects_different_runtime(tmp_path: Path) -> None:
    runs = [tmp_path / str(i) for i in range(2)]
    record = {}
    for run in runs:
        directory = run / "config/serving-overlay"
        directory.mkdir(parents=True)
        for filename, key in (
            ("gemma4_tool_parser.py", "patched_sha256"),
            ("sitecustomize.py", "bootstrap_sha256"),
        ):
            (directory / filename).write_text(filename)
            record[key] = hashlib.sha256(filename.encode()).hexdigest()
        (directory / "metadata.json").write_text(json.dumps(record))
        (run / "run.json").write_text(json.dumps({"serving_parser_overlay": record}))
    assert continuation_parser(runs) == runs[0] / "config/serving-overlay"
    (runs[0] / "config/serving-overlay/sitecustomize.py").write_text("modified")
    with pytest.raises(ValueError, match="input changed"):
        continuation_parser(runs)
    (runs[1] / "run.json").write_text('{"serving_parser_overlay": null}')
    with pytest.raises(ValueError, match="differs between runs"):
        continuation_parser(runs)
