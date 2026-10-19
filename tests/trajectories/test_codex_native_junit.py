from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

import pytest

from gemma4_agent.trajectories.codex_native_junit import SNAPSHOT_TEARDOWN, read_native_junit


def report(
    path: Path, *, first: str = "failure", second: str = "snapshot", count: int = 2
) -> bytes:
    suite = Element("testsuite", tests=str(count))
    for kind in [first, second]:
        case = SubElement(
            suite, "testcase", file="test_api.py", classname="test_api", name="test_schema"
        )
        if kind == "failure":
            SubElement(
                case, "failure", message="AssertionError: assert actual == expected"
            ).text = "assert actual == expected"
        elif kind == "snapshot":
            SubElement(case, "error", message=SNAPSHOT_TEARDOWN)
        elif kind == "setup":
            SubElement(case, "error", message='failed on setup with "NameError: Missing"')
        elif kind == "teardown":
            SubElement(
                case, "error", message='failed on teardown with "OSError: fixture cleanup failed"'
            )
        elif kind == "skip":
            SubElement(case, "skipped", message="skip")
    raw = tostring(suite)
    path.write_bytes(raw)
    return raw


def test_known_snapshot_duplicate_stays_failure_and_original_bytes_remain(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    raw = report(path)
    tests, evidence = read_native_junit(path, "pytest_snapshot_reports_v1")
    assert tests == {"test_api.py::test_api::test_schema": "fail"}
    assert path.read_bytes() == raw
    assert len(evidence["coalesced_reports"]) == 1
    assert evidence["coalesced_reports"][0]["retained_status"] == "fail"
    assert "failed on teardown" in evidence["coalesced_reports"][0]["duplicate_teardown_xml"]
    assert evidence["original_junit_replaced"] is False


def test_original_strict_profile_still_refuses_duplicate_identity(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    report(path)
    with pytest.raises(ValueError, match="duplicate test identities"):
        read_native_junit(path, "strict_v1")
    assert not path.with_name("junit.normalized-snapshot.xml").exists()


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("pass", "snapshot"),
        ("failure", "setup"),
        ("failure", "teardown"),
        ("failure", "failure"),
        ("skip", "snapshot"),
        ("snapshot", "failure"),
    ],
)
def test_other_duplicate_or_infrastructure_reports_never_coalesce(
    tmp_path: Path, first: str, second: str
) -> None:
    path = tmp_path / "junit.xml"
    raw = report(path, first=first, second=second)
    with pytest.raises(ValueError, match=r"Unsupported duplicate|not a snapshot assertion"):
        read_native_junit(path, "pytest_snapshot_reports_v1")
    assert path.read_bytes() == raw


def test_inconsistent_original_test_counter_is_not_repaired(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    report(path, count=3)
    with pytest.raises(ValueError, match="Original JUnit test counters"):
        read_native_junit(path, "pytest_snapshot_reports_v1")


def test_unique_setup_error_remains_error(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    suite = Element("testsuite", tests="1")
    case = SubElement(
        suite, "testcase", file="test_api.py", classname="test_api", name="test_schema"
    )
    SubElement(case, "error", message='failed on setup with "NameError: Missing"')
    path.write_bytes(tostring(suite))
    tests, evidence = read_native_junit(path, "pytest_snapshot_reports_v1")
    assert tests == {"test_api.py::test_api::test_schema": "error"}
    assert evidence["coalesced_reports"] == []
