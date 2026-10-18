from pathlib import Path

from gemma4_agent.data_pipeline.environment import infer_environment, setup_requirements
from gemma4_agent.data_pipeline.models import Candidate
from gemma4_agent.data_pipeline.setup_metadata import setup_keywords
from tests.data_pipeline.test_mass_verification import snapshot


def test_setup_kwargs_preserve_complete_dependencies_without_running_source(
    tmp_path: Path, candidate: Candidate
) -> None:
    path = tmp_path / "snapshot.tgz"
    source = f"""
from pathlib import Path
Path({str(tmp_path / "executed")!r}).touch()
marker = '; sys_platform != "win32"'
runtime = ["aiofiles>=0.6", "multidict>=5,<7", "uvloop>=0.15" + marker]
testing = ["pytest==7.1.*", "pytest-sanic"]
extras = {{"test": testing, "http3": ["aioquic"], "docs": build_docs()}}
settings = {{"name": "library", "version": compute_version(), "python_requires": ">=3.8"}}
settings["install_requires"] = runtime
settings["extras_require"] = extras
setup(**settings)
"""
    snapshot(
        path,
        {
            "setup.py": source,
            "tox.ini": "[testenv]\nextras=test, http3\ncommands=pytest",
            "tests/test_api.py": "def test_api(): pass",
        },
    )
    plan = infer_environment(path, candidate)
    assert {"aiofiles>=0.6", "multidict<7,>=5", "pytest==7.1.*", "pytest-sanic", "aioquic"} <= set(
        plan.requirements
    )
    assert any(value.startswith("uvloop>=0.15;") for value in plan.requirements)
    assert plan.requires_python == [">=3.8"]
    assert not (tmp_path / "executed").exists()


def test_setup_unknown_reassignment_does_not_keep_stale_requirements() -> None:
    source = 'requirements=["stale"]\nrequirements=read_from_host()\nsetup(install_requires=requirements, tests_require=["pytest"])'
    assert setup_requirements(source) == ["pytest"]


def test_setup_unknown_extra_does_not_drop_known_test_dependencies() -> None:
    source = (
        'extras={"test": ["pytest", "httpx"], "dev": compute_dev()}\nsetup(extras_require=extras)'
    )
    assert set(setup_requirements(source)) == {"pytest", "httpx"}


def test_setup_declarative_lists_and_dictionary_unpacking() -> None:
    source = 'base=["httpx"]\ntesting=base+["pytest"]\nidentity={"name":"library"}\nsettings={**identity,"tests_require":testing}\nsetup(**settings)'
    assert setup_keywords(source)[0]["name"] == "library"
    assert setup_requirements(source) == ["httpx", "pytest"]


def test_setup_repeated_concatenation_is_bounded() -> None:
    source = 'items=["package"]\n' + "items=items+items\n" * 30
    assert setup_requirements(source + "setup(install_requires=items)") == []
