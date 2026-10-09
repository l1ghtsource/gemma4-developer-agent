import re
from datetime import UTC, datetime
from pathlib import Path

from scripts import ROOT


def create_diagnostic(kind: str, run_id: str | None = None, *, root: Path = ROOT) -> Path:
    if re.fullmatch(r"[a-z][a-z0-9-]*", kind) is None:
        raise ValueError("Diagnostic kind must be a lowercase directory name")
    now = datetime.now(UTC)
    run_id = run_id or f"{now:%Y-%m-%d}_{now:%H%M%S%f}_{kind}"
    if Path(run_id).name != run_id or not run_id.startswith(f"{now:%Y-%m-%d}_"):
        raise ValueError("run_id must be a single directory name with today's UTC date prefix")
    run = root / ".runtime/diagnostics" / kind / run_id
    run.mkdir(parents=True)
    return run
