import importlib.metadata
import subprocess
import sys
from pathlib import Path

import pytest

from gemma4_agent.harnesses.native_assets import install_console_scripts
from gemma4_agent.harnesses.native_repograph_agentless import (
    TEXT_CONTEXT_BUDGET,
    load_context_module,
)


def test_context_substitution_changes_only_numeric_budget_and_keeps_prompts(tmp_path: Path) -> None:
    source = tmp_path / "stage.py"
    source.write_text(
        'PROMPT = "Original limit text 128000, keep all exact words"\n'
        "def accepts(count):\n"
        "    return count < 128000\n"
    )
    events: list[dict] = []
    name = "repograph_fixture_context"
    try:
        module = load_context_module(name, source, events)
        assert module.__dict__["PROMPT"] == "Original limit text 128000, keep all exact words"
        assert module.__dict__["accepts"](TEXT_CONTEXT_BUDGET - 1)
        assert not module.__dict__["accepts"](TEXT_CONTEXT_BUDGET)
        assert events[0]["original_context_tokens"] == 128000
        assert len(events) == 1
        assert "count < 128000" in source.read_text()
    finally:
        sys.modules.pop(name, None)


def test_isolated_console_entry_ignores_conflicting_host_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "fixture_entry.py").write_text('def main():\n    print("isolated console")\n')
    entry = importlib.metadata.EntryPoint(
        name="fixture-console", value="fixture_entry:main", group="console_scripts"
    )

    class Distribution:
        entry_points = (entry,)

    def distributions(*, path: list[str]) -> list[Distribution]:
        assert path == [str(site)]
        return [Distribution()]

    monkeypatch.setattr(importlib.metadata, "distributions", distributions)
    host_entry = importlib.metadata.EntryPoint(
        name="fixture-console", value="host_package:main", group="console_scripts"
    )
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda **kwargs: importlib.metadata.EntryPoints([host_entry]),
    )
    result = install_console_scripts(
        Path(sys.executable), tmp_path / "bin", ["fixture-console"], site=site
    )
    assert result == {"fixture-console": "fixture_entry:main"}
    command = subprocess.run(
        [str(tmp_path / "bin/fixture-console")], capture_output=True, text=True, check=True
    )
    assert command.stdout == "isolated console\n"
