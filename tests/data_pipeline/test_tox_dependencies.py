from pathlib import Path, PurePosixPath

import pytest

from gemma4_agent.data_pipeline.environment import infer_environment
from gemma4_agent.data_pipeline.models import Candidate
from gemma4_agent.data_pipeline.tox_dependencies import tox_test_requirements
from tests.data_pipeline.test_mass_verification import snapshot


def test_tox_matrix_keeps_conditional_constraints_and_python_versions_separate(
    tmp_path: Path, candidate: Candidate
) -> None:
    path = tmp_path / "snapshot.tgz"
    text = """[tox]
envlist=py{311,312}-django{42,50},py312-windows,pypy312,lint
[testenv]
deps=
    pytest
    Babel
    django42: Django>=4.2,<4.3
    django50: Django>=5,<5.1
    py311: legacy-only
    windows: pywin32
    pypy312: unsupported-interpreter-package
commands=pytest
[testenv:lint]
deps=unrelated-lint-package
commands=never-run-this-command
"""
    snapshot(
        path,
        {
            "tox.ini": text,
            "pyproject.toml": '[project]\nname="library"',
            "tests/test_api.py": "def test_api(): pass",
        },
    )
    before = path.read_bytes()
    first = infer_environment(path, candidate, python_version="3.12")
    second = infer_environment(path, candidate, python_version="3.12", dependency_branch=1)
    assert first.dependency_branches == 2
    assert {"Babel", "Django<5.1,>=5", "pytest"} <= set(first.requirements)
    assert "Django<4.3,>=4.2" in second.requirements
    assert not any(
        "legacy-only" in value or "unrelated-lint" in value for value in first.requirements
    )
    assert not any("never-run-this" in value for value in first.requirements)
    assert path.read_bytes() == before


def test_tox_inherited_requirements_resolve_inside_base_package() -> None:
    text = """[tox]
envlist=py312
[testenv]
deps=-r{toxinidir}/requirements/tests.txt
commands=pytest
[testenv:py312]
deps=
    {[testenv]deps}
    extra-test-plugin
"""
    variants = tox_test_requirements(
        text,
        {
            "pkg/requirements/tests.txt": "pytest\n-r common.txt",
            "pkg/requirements/common.txt": "httpx",
        },
        PurePosixPath("pkg"),
        "3.12",
    )
    assert variants == [("py312", ["extra-test-plugin", "httpx", "pytest"])]


@pytest.mark.parametrize("reference", ["../outside.txt", "/tmp/secret.txt", "missing.txt"])
def test_tox_references_never_read_host_files(reference: str) -> None:
    with pytest.raises(ValueError, match="Missing or unsafe Tox requirement file"):
        tox_test_requirements(f"[testenv]\ndeps=-r {reference}", {}, PurePosixPath("."), "3.12")


def test_tox_common_django_dependencies_prefer_stable_matrix() -> None:
    text = """[tox]
envlist=dj42,dj50,djmain
[testenv]
deps=
    Babel
    dj42: Django>=4.2,<4.3
    dj50: Django>=5,<5.1
    djmain: https://github.com/django/django/archive/main.tar.gz
commands=python -m django test
"""
    variants = tox_test_requirements(text, {}, PurePosixPath("."), "3.12")
    assert variants[0] == ("dj50", ["Babel", "Django>=5,<5.1"])
    assert variants[-1][0] == "djmain"


def test_tox_spaced_factor_selectors_and_safe_parent_references() -> None:
    text = """[tox]
envlist=py312-django42
[testenv]
deps=
    django32, django40, django41, django42: cx-Oracle
    -r ../requirements/test.txt
commands=pytest
"""
    assert tox_test_requirements(
        text,
        {"requirements/test.txt": "pytest\n"},
        PurePosixPath("package"),
        "3.12",
    ) == [("py312-django42", ["cx-Oracle", "pytest"])]


def test_tox_editable_extras_expand_declared_base_dependencies(
    tmp_path: Path, candidate: Candidate
) -> None:
    path = tmp_path / "snapshot.tgz"
    snapshot(
        path,
        {
            "pyproject.toml": '[project]\nname="library"\n[project.optional-dependencies]\noracle=["cx-Oracle"]',
            "tox.ini": "[testenv]\ndeps=-e .[oracle]\ncommands=pytest",
            "tests/test_api.py": "def test_api(): pass",
        },
    )
    plan = infer_environment(path, candidate)
    assert "cx-Oracle" in plan.requirements
    assert not any("library" in value for value in plan.requirements)


def test_tox_brace_factor_extras_preserve_repository_constraints(
    tmp_path: Path, candidate: Candidate
) -> None:
    path = tmp_path / "snapshot.tgz"
    snapshot(
        path,
        {
            "setup.py": 'from setuptools import setup\nsetup(name="library")',
            "setup.cfg": "[metadata]\nname=library\n[options.extras_require]\nredis=redis>=4\nspeedup=bitarray<3\ntests=pytest==8.2.0",
            "tox.ini": """[tox]
envlist=py312-redis # py311-redis and docs are comments
[testenv]
deps=
    .[tests]
    {py311,py312}-redis: redis!=5.0.1
extras=
    {py311,py312}-redis: redis,speedup
commands=pytest
""",
            "tests/test_api.py": "def test_api(): pass",
        },
    )
    plan = infer_environment(path, candidate)
    assert {"redis>=4", "redis!=5.0.1", "bitarray<3", "pytest==8.2.0"} <= set(plan.requirements)
    assert plan.dependency_branches == 1


def test_tox_environment_variable_is_not_interpreted_as_factor() -> None:
    with pytest.raises(ValueError, match="explicit variable profile"):
        tox_test_requirements(
            "[testenv]\ndeps={env:PACKAGE:pytest}\ncommands=pytest",
            {},
            PurePosixPath("."),
            "3.12",
        )
