import json
import subprocess
from pathlib import Path

import pytest

from gemma4_agent.harnesses.assets.contract_context import contract_context


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "api.py").write_text(
        "class Client:\n    async def fetch(self, limit=2, *, strict=True):\n"
        "        return limit\n\nclass Other:\n    def fetch(self):\n        return 3\n"
    )
    (tmp_path / "caller.py").write_text(
        "from api import Client\nasync def invoke(c):\n    return await c.fetch()\n"
    )
    (tmp_path / "export.py").write_text("from api import Client\n__all__ = ['fetch']\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return tmp_path


def test_async_default_and_possible_caller_are_visible_without_executing_source(repo: Path) -> None:
    before = {p: p.read_bytes() for p in repo.glob("*.py")}
    report = contract_context(repo, "api.py", "Client.fetch")
    assert report["definition"]["kind"] == "AsyncFunctionDef"
    assert "limit=2" in report["definition"]["signature"]
    assert "strict=True" in report["definition"]["signature"]
    assert any(h["path"] == "caller.py" and "c.fetch()" in h["text"] for h in report["use_sites"])
    assert "not resolved call edges" in report["limitations"]
    assert before == {p: p.read_bytes() for p in repo.glob("*.py")}
    assert contract_context(repo, "api.py", "3")["definition"]["name"] == "Client.fetch"


def test_ambiguous_symbols_require_an_observed_qualified_site(repo: Path) -> None:
    report = contract_context(repo, "api.py", "fetch")
    assert report["error"] == "Symbol is missing or ambiguous"
    assert report["candidates"] == ["Client.fetch", "Other.fetch"]


def test_escaped_paths_and_symlinks_are_rejected(repo: Path, tmp_path: Path) -> None:
    outside = tmp_path.parent / (tmp_path.name + "-outside.py")
    outside.write_text("secret = 1\n")
    (repo / "link.py").symlink_to(outside)
    for name in ("../" + outside.name, "link.py"):
        with pytest.raises(ValueError, match="escapes"):
            contract_context(repo, name, "1")


def test_many_name_hits_are_bounded_and_do_not_hide_truncation(repo: Path) -> None:
    (repo / "many.py").write_text("\n".join(f"x{i} = obj.fetch()" for i in range(80)) + "\n")
    subprocess.run(["git", "add", "many.py"], cwd=repo, check=True)
    report = contract_context(repo, "api.py", "Client.fetch")
    assert report["omitted_use_sites"] >= 78
    assert len([h for h in report["use_sites"] if h["path"] == "many.py"]) == 2
    assert len(json.dumps(report)) < 6000
