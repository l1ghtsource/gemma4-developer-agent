import importlib
import sys
from pathlib import Path
from typing import Any

from scripts import ROOT


def sample_settings(submission: Path) -> Any:
    """Load project configuration logic inside the official Python 3.12 runtime."""
    source = str(ROOT / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    module = importlib.import_module("gemma4_agent.evaluation.submission")
    return module.read_sample_settings(submission)
