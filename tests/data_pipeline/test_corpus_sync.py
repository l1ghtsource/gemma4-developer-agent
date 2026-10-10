import json
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline import corpus_sync


def test_publication_refresh_is_atomic_and_skips_unchanged_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "dataset"
    output.mkdir()
    (output / "old").write_text("preserved")
    signature = ["first"]
    calls = []
    monkeypatch.setattr(corpus_sync, "publication_signature", lambda *_: signature[0])

    def export(_run: Path, destination: Path, **_kwargs: object) -> dict[str, object]:
        calls.append(destination)
        destination.mkdir()
        (destination / "tasks.jsonl").write_text(signature[0])
        return {"accepted_count": len(calls), "known_quality_excluded": ["bad"]}

    monkeypatch.setattr(corpus_sync, "export_corpus", export)
    for index in range(5):
        signature[0] = str(index)
        state = corpus_sync.sync_once(tmp_path, output, [])
        assert output.is_symlink()
        assert (output / "tasks.jsonl").read_text() == str(index)
        assert state["accepted_count"] == index + 1
        corpus_sync.sync_once(tmp_path, output, [])
        assert len(calls) == index + 1
    storage = tmp_path / ".dataset-publisher"
    assert (storage / "initial-release/old").read_text() == "preserved"
    assert len(list(storage.glob("release-*"))) == 3
    assert json.loads((storage / "publication.json").read_text())["known_quality_excluded"] == 1


def test_export_failure_keeps_previous_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "dataset"
    output.mkdir()
    (output / "tasks.jsonl").write_text("previous")
    monkeypatch.setattr(corpus_sync, "publication_signature", lambda *_: "changed")

    def export(_run: Path, destination: Path, **_kwargs: object) -> dict[str, object]:
        destination.with_name(destination.name + ".partial").mkdir()
        raise ValueError("Invalid evidence")

    monkeypatch.setattr(corpus_sync, "export_corpus", export)
    with pytest.raises(ValueError, match="Invalid evidence"):
        corpus_sync.sync_once(tmp_path, output, [])
    assert (output / "tasks.jsonl").read_text() == "previous"
    assert not list((tmp_path / ".dataset-publisher").glob("*.partial"))
