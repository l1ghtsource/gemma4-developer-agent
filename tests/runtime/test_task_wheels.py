import pytest

from scripts.runtime.build_task_wheels import metadata_pins


def test_profiles_use_base_constraints_and_lock_without_test_feedback() -> None:
    project = '[project]\ndependencies = ["starlette>=0.40,<0.49"]\n'
    lock = '[[package]]\nname = "pygments"\nversion = "2.15.1"\n[[package]]\nname = "attrs"\nversion = "21.4.0"\n'
    assert metadata_pins(
        project,
        lock,
        {"starlette": ["1.6.0", "0.48.0", "0.40.0"]},
        "-e .[all]\ndirty-equals==0.9.0\npytest-httpbin==2.0.0\npytest<9\n",
    ) == {
        "starlette": "0.48.0",
        "pygments": "2.15.1",
        "attrs": "21.4.0",
        "dirty-equals": "0.9.0",
        "pytest-httpbin": "2.0.0",
    }


def test_profiles_reject_unsatisfied_base_dependency() -> None:
    with pytest.raises(ValueError, match="No available wheel satisfies"):
        metadata_pins(
            '[project]\ndependencies = ["starlette<0.49"]\n', "", {"starlette": ["1.6.0"]}
        )
