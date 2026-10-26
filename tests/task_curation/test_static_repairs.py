import json

import pytest

from gemma4_agent.task_curation.static_repairs import audit_python_repair, unresolved_globals


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (
            "def test_a():\n    assert True\n",
            "def test_a():\n    assert local_path\n",
            ["local_path"],
        ),
        ("def test_a():\n    assert missing\n", "\n\ndef test_a():\n    assert missing\n", []),
        ("def test_a():\n    assert missing\n", "def test_b():\n    assert missing\n", ["missing"]),
        (
            "value = 1\ndef test_a():\n    assert value\n",
            "def test_a():\n    assert value\n",
            ["value"],
        ),
        ("def test_a():\n    assert old\n", "def test_a():\n    assert old and new\n", ["new"]),
    ],
)
def test_introduced_bindings_and_offset_stable_baselines(before, after, expected):
    report = audit_python_repair({"test_a.py": before}, {"test_a.py": after})
    assert [d["name"] for d in report["files"][0]["introduced_findings"]] == expected
    assert report["passed"] is (not expected)
    assert report["source_executed"] is False
    assert report["files"][0]["before_sha256"] != report["files"][0]["after_sha256"]


@pytest.mark.parametrize(
    "source",
    [
        "def test_a(tmp_path):\n    assert str(tmp_path)\n",
        "import pathlib as p\ndef test_a():\n    assert p.Path(__file__)\n",
        "def test_a():\n    assert helper()\ndef helper():\n    return True\n",
        "def outer(x):\n    def inner():\n        return x\n    return inner\n",
        "def test_a(xs):\n    assert all(x for x in xs)\n",
        "class A:\n    def method(self):\n        return super().method()\n",
        "def initialize():\n    global VALUE\n    VALUE = 1\ndef test_a():\n    assert VALUE\n",
    ],
)
def test_lexical_bindings_imports_closures_and_builtins(source):
    assert unresolved_globals(source) == ([], [])


def test_other_function_and_class_locals_do_not_bind_method_globals():
    source = "def setup():\n    local_path = 1\nclass T:\n    value = 1\n    def test(self):\n        assert local_path and value\n"
    findings, _ = unresolved_globals(source)
    assert {d["name"] for d in findings} == {"local_path", "value"}


@pytest.mark.parametrize("prefix", ["from module import *\n", "globals().update({'missing': 1})\n"])
def test_dynamic_namespaces_are_explicit_holds_not_silent_pass(prefix):
    before = prefix + "def test_a():\n    assert True\n"
    report = audit_python_repair(
        {"test_a.py": before}, {"test_a.py": before + "    assert missing\n"}
    )
    assert not report["passed"]
    assert report["files"][0]["derived_dynamic_namespace"]


def test_no_source_import_or_execution_and_old_diagnostics_retained(tmp_path):
    marker = tmp_path / "must-not-exist"
    before = f"raise RuntimeError('must not execute')\nopen({str(marker)!r}, 'w')\ndef test_a():\n    assert old\n"
    after = before.replace("assert old", "assert old and fresh")
    report = audit_python_repair({"test_a.py": before}, {"test_a.py": after})
    assert not marker.exists()
    assert [d["name"] for d in report["files"][0]["baseline_findings"]] == ["old"]
    assert [d["name"] for d in report["files"][0]["introduced_findings"]] == ["fresh"]
    assert json.loads(json.dumps(report)) == report


def test_same_name_different_scope_cannot_hide_introduced_failure():
    before = "def test_a():\n    assert missing\ndef test_b():\n    assert True\n"
    report = audit_python_repair(
        {"test_a.py": before}, {"test_a.py": before + "    assert missing\n"}
    )
    assert not report["passed"]
    assert len(report["files"][0]["introduced_findings"]) == 1


def test_unchanged_files_are_not_revalidated_and_new_files_require_preimage():
    assert audit_python_repair({"test_a.py": "invalid!!!"}, {"test_a.py": "invalid!!!"})["passed"]
    with pytest.raises(ValueError, match="pre-edit"):
        audit_python_repair({}, {"test_new.py": "assert missing\n"})
