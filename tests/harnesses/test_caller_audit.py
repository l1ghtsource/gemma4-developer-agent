import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from gemma4_agent.harnesses.assets.caller_audit import audit_callers

type RepositoryFactory = Callable[[dict[str, str]], Path]


@pytest.fixture
def repository(tmp_path: Path) -> RepositoryFactory:
    def create(files: dict[str, str]) -> Path:
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
        for name, content in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-qm",
                "base",
            ],
            cwd=tmp_path,
            check=True,
        )
        return tmp_path

    return create


def run_caller(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-c", "from caller import invoke; assert invoke() == 2"],
        cwd=root,
        capture_output=True,
        text=True,
    )


def test_removed_keyword_finds_actual_incomplete_caller_without_executing_source(
    repository: RepositoryFactory,
) -> None:
    root = repository(
        {
            "api.py": "def helper(value, *, obsolete=False):\n    return value\n",
            "caller.py": "from api import helper as h\ndef invoke():\n    return h(2, obsolete=True)\n",
        }
    )
    assert run_caller(root).returncode == 0
    (root / "api.py").write_text("def helper(value):\n    return value\n")
    failed = run_caller(root)
    assert failed.returncode != 0
    assert "unexpected keyword argument 'obsolete'" in failed.stderr
    before = {p: p.read_bytes() for p in root.glob("*.py")}
    report = audit_callers(root)
    assert report["status"] == "static_call_mismatch_candidates"
    assert report["findings"] == [
        {
            "path": "caller.py",
            "line": 3,
            "target": "api.helper",
            "errors": ["unexpected keyword: obsolete"],
            "call": "h(2, obsolete=True)",
        }
    ]
    assert before == {p: p.read_bytes() for p in root.glob("*.py")}
    (root / "caller.py").write_text("from api import helper as h\ndef invoke():\n    return h(2)\n")
    assert run_caller(root).returncode == 0
    assert audit_callers(root)["total_findings"] == 0


@pytest.mark.parametrize(
    ("old", "new", "call", "reason"),
    [
        ("x, y=2", "x", "helper(1, 2)", "too many positional arguments"),
        ("x=1", "x", "helper()", "missing argument: x"),
        ("x=1", "*, x", "helper()", "missing keyword-only argument: x"),
        ("x, **kwargs", "x", "helper(1, option=2)", "unexpected keyword: option"),
        ("x", "x, /", "helper(x=1)", "unexpected keyword: x"),
        ("y=2, x=1", "x, y=2", "helper(1, x=2)", "duplicate argument: x"),
    ],
)
def test_literal_binding_changes_detect_new_errors(
    repository: RepositoryFactory, old: str, new: str, call: str, reason: str
) -> None:
    root = repository(
        {
            "api.py": f"def helper({old}):\n    return 1\n",
            "caller.py": f"from api import helper\n{call}\n",
        }
    )
    (root / "api.py").write_text(f"def helper({new}):\n    return 1\n")
    assert reason in audit_callers(root)["findings"][0]["errors"]


def test_preexisting_error_and_unpacked_arguments_are_not_new_mismatches(
    repository: RepositoryFactory,
) -> None:
    root = repository(
        {
            "api.py": "def helper(x, *, obsolete=False):\n    return x\n",
            "caller.py": "from api import helper\nhelper()\nhelper(*values, obsolete=True)\nhelper(1, **options)\n",
        }
    )
    (root / "api.py").write_text("def helper(x):\n    return x\n")
    assert audit_callers(root)["total_findings"] == 0


@pytest.mark.parametrize(
    "binding", ["import pkg.api as a", "from . import api as a", "from .api import helper as a"]
)
def test_module_aliases_and_relative_imports(repository: RepositoryFactory, binding: str) -> None:
    call = "a(1, obsolete=True)" if "helper" in binding else "a.helper(1, obsolete=True)"
    root = repository(
        {
            "pkg/__init__.py": "",
            "pkg/api.py": "async def helper(x, *, obsolete=False):\n    return x\n",
            "pkg/caller.py": f"{binding}\n{call}\n",
        }
    )
    (root / "pkg/api.py").write_text("async def helper(x):\n    return x\n")
    report = audit_callers(root)
    assert report["findings"][0]["target"] == "pkg.api.helper"
    assert report["findings"][0]["path"] == "pkg/caller.py"


def test_package_initialization_and_unaliased_module_imports(repository: RepositoryFactory) -> None:
    root = repository(
        {
            "src/pkg/__init__.py": "def helper(x, *, obsolete=False):\n    return x\n",
            "src/pkg/caller.py": "import pkg\npkg.helper(1, obsolete=True)\n",
            "src/other.py": "from pkg import helper\nhelper(1, obsolete=True)\n",
        }
    )
    (root / "src/pkg/__init__.py").write_text("def helper(x):\n    return x\n")
    assert audit_callers(root)["total_findings"] == 2


@pytest.mark.parametrize(
    "shadow",
    [
        "def run(helper):\n    helper(1, obsolete=True)\n",
        "helper = replacement\nhelper(1, obsolete=True)\n",
        "def run():\n    def helper(x, **kwargs):\n        return x\n    helper(1, obsolete=True)\n",
    ],
)
def test_shadowed_bindings_do_not_claim_resolved_calls(
    repository: RepositoryFactory, shadow: str
) -> None:
    root = repository(
        {
            "api.py": "def helper(x, *, obsolete=False):\n    return x\n",
            "caller.py": "from api import helper\n" + shadow,
        }
    )
    (root / "api.py").write_text("def helper(x):\n    return x\n")
    assert audit_callers(root)["total_findings"] == 0


def test_decorators_methods_and_reexports_remain_outside_resolved_scope(
    repository: RepositoryFactory,
) -> None:
    root = repository(
        {
            "api.py": "@adapt\ndef helper(x, *, obsolete=False):\n    return x\nclass C:\n    def method(self, flag=False):\n        return flag\n",
            "caller.py": "from api import helper, C\nhelper(1, obsolete=True)\nC().method(flag=True)\n",
        }
    )
    (root / "api.py").write_text(
        "@adapt\ndef helper(x):\n    return x\nclass C:\n    def method(self):\n        return 1\n"
    )
    assert audit_callers(root)["total_signature_changes"] == 0


@pytest.mark.parametrize(
    "definition",
    [
        "def helper(x, **kwargs):\n    return x\n",
        "class helper:\n    def __init__(self, x, **kwargs):\n        self.x = x\n",
    ],
)
def test_local_declaration_collision_does_not_resolve_to_an_import(
    repository: RepositoryFactory, definition: str
) -> None:
    root = repository(
        {
            "api.py": "def helper(x, *, obsolete=False):\n    return x\n",
            "caller.py": "from api import helper\n" + definition + "helper(1, obsolete=True)\n",
        }
    )
    (root / "api.py").write_text("def helper(x):\n    return x\n")
    assert audit_callers(root)["total_findings"] == 0


def test_removed_function_reports_stale_reference_but_class_replacement_is_unresolved(
    repository: RepositoryFactory,
) -> None:
    root = repository(
        {"api.py": "def helper(x):\n    return x\ndef invoke():\n    return helper(1)\n"}
    )
    (root / "api.py").write_text(
        "def renamed(x):\n    return x\ndef invoke():\n    return helper(1)\n"
    )
    assert audit_callers(root)["findings"][0]["errors"] == ["removed function reference"]
    (root / "api.py").write_text(
        "class helper:\n    def __init__(self, x):\n        self.x = x\ndef invoke():\n    return helper(1)\n"
    )
    assert audit_callers(root)["total_signature_changes"] == 0


def test_source_with_side_effects_is_not_imported_and_tests_are_not_scanned(
    repository: RepositoryFactory,
) -> None:
    root = repository(
        {
            "api.py": "raise RuntimeError('must not execute')\ndef helper(x, *, obsolete=False):\n    return x\n",
            "test_hidden.py": "from api import helper\nhelper(1, obsolete=True)\n",
            "caller.py": "from api import helper\nhelper(1, obsolete=True)\n",
        }
    )
    (root / "api.py").write_text(
        "raise RuntimeError('must not execute')\ndef helper(x):\n    return x\n"
    )
    report = audit_callers(root)
    assert report["total_findings"] == 1
    assert report["findings"][0]["path"] == "caller.py"


def test_ambiguous_modules_and_escaped_symlinks_are_not_read_as_target_source(
    repository: RepositoryFactory, tmp_path: Path
) -> None:
    root = repository(
        {
            "api.py": "def helper(x, *, obsolete=False):\n    return x\n",
            "src/api.py": "def helper(x):\n    return x\n",
            "caller.py": "from api import helper\nhelper(1, obsolete=True)\n",
        }
    )
    (root / "api.py").write_text("def helper(x):\n    return x\n")
    assert audit_callers(root)["total_signature_changes"] == 0
    outside = tmp_path.parent / (tmp_path.name + "-outside.py")
    outside.write_text("secret = 1\n")
    (root / "caller.py").unlink()
    (root / "caller.py").symlink_to(outside)
    assert audit_callers(root)["total_findings"] == 0


def test_bounded_findings_preserve_omission_counts(repository: RepositoryFactory) -> None:
    root = repository(
        {
            "api.py": "def helper(x, *, obsolete=False):\n    return x\n",
            "caller.py": "from api import helper\n" + "helper(1, obsolete=True)\n" * 80,
        }
    )
    (root / "api.py").write_text("def helper(x):\n    return x\n")
    report = audit_callers(root)
    assert report["total_findings"] == 80
    assert report["omitted_findings"] == 80 - len(report["findings"])
    assert len(json.dumps(report, ensure_ascii=False).encode()) <= 4500


def test_standalone_skill_execution_uses_workspace_without_extra_imports(
    repository: RepositoryFactory, tmp_path: Path
) -> None:
    root = repository(
        {
            "api.py": "def helper(x, *, obsolete=False):\n    return x\n",
            "caller.py": "from api import helper\nhelper(1, obsolete=True)\n",
        }
    )
    (root / "api.py").write_text("def helper(x):\n    return x\n")
    assets = Path(__file__).parents[2] / "src/gemma4_agent/harnesses/assets"
    script = tmp_path / "callers.py"
    script.write_text((assets / "caller_audit.py").read_text() + f"\nmain(Path({str(root)!r}))\n")
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout)["total_findings"] == 1
