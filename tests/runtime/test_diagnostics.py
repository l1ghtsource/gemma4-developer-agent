from pathlib import Path

import pytest

from scripts.runtime.diagnostics import create_diagnostic


@pytest.mark.parametrize("kind", ["sample-smoke", "gold-health", "runtime-readiness"])
def test_technical_runs_leave_experiments_untouched(tmp_path: Path, kind: str) -> None:
    index = tmp_path / "experiments/README.md"
    index.parent.mkdir()
    index.write_text("Research comparisons only.\n")
    run = create_diagnostic(kind, root=tmp_path)
    assert run.parent == tmp_path / ".runtime/diagnostics" / kind
    assert list(index.parent.iterdir()) == [index]
    assert index.read_text() == "Research comparisons only.\n"
    with pytest.raises(FileExistsError):
        create_diagnostic(kind, run.name, root=tmp_path)


@pytest.mark.parametrize("kind", ["../experiments", "", "/tmp"])
def test_diagnostic_kind_cannot_escape_runtime(tmp_path: Path, kind: str) -> None:
    with pytest.raises(ValueError, match="Diagnostic kind"):
        create_diagnostic(kind, root=tmp_path)
