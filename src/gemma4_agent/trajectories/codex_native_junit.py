import hashlib
import re
from pathlib import Path
from typing import Any, Literal
from xml.etree.ElementTree import tostring

from defusedxml import ElementTree

from gemma4_agent.data_pipeline.junit import parse_junit

type NativeJunitProfile = Literal["strict_v1", "pytest_snapshot_reports_v1"]

SNAPSHOT_TEARDOWN = (
    'failed on teardown with "Failed: some snapshots in this test have incorrect values.\n'
    "If you just created this value with --inline-snapshot=create, the value is now created "
    'and you can ignore this message."'
)


def read_native_junit(
    path: Path, profile: NativeJunitProfile
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Coalesce only a known duplicate snapshot teardown after a real call failure."""
    if profile not in {"strict_v1", "pytest_snapshot_reports_v1"}:
        raise ValueError("Unknown private native JUnit profile")
    evidence: dict[str, Any] = {
        "profile": profile,
        "original_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "coalesced_reports": [],
    }
    if profile == "strict_v1":
        return parse_junit(path), evidence
    tree = ElementTree.parse(path)
    groups: dict[tuple[str, str, str], list[Any]] = {}
    parents = {}
    for suite in tree.iter("testsuite"):
        cases = suite.findall("testcase")
        if (
            not suite.findall("testsuite")
            and "tests" in suite.attrib
            and int(suite.attrib["tests"]) != len(cases)
        ):
            raise ValueError("Original JUnit test counters differ from recorded test cases")
        for case in cases:
            key = (case.get("file", ""), case.get("classname", ""), case.get("name", ""))
            if not key[2]:
                raise ValueError("JUnit has a missing test identity")
            groups.setdefault(key, []).append(case)
            parents[id(case)] = suite
    for key, cases in groups.items():
        if len(cases) == 1:
            continue
        failures = [
            c
            for c in cases
            if len(c.findall("failure")) == 1
            and c.find("error") is None
            and c.find("skipped") is None
        ]
        errors = [
            c
            for c in cases
            if len(c.findall("error")) == 1
            and c.find("failure") is None
            and c.find("skipped") is None
        ]
        if (
            len(cases) != 2
            or len(failures) != 1
            or len(errors) != 1
            or cases[0] is not failures[0]
            or cases[1] is not errors[0]
            or parents[id(cases[0])] is not parents[id(cases[1])]
        ):
            raise ValueError("Unsupported duplicate native JUnit test identity")
        failure = failures[0].find("failure")
        error = errors[0].find("error")
        assert failure is not None
        assert error is not None
        details = failure.get("message", "") + (failure.text or "")
        if error.get("message") != SNAPSHOT_TEARDOWN or not re.search(
            r"\bAssertionError\b|(?:^|\n)\s*(?:E\s+)?assert\s", details
        ):
            raise ValueError(
                "Duplicate JUnit report is not a snapshot assertion plus known teardown"
            )
        evidence["coalesced_reports"].append(
            {
                "test_id": "::".join(key),
                "retained_status": "fail",
                "duplicate_teardown_xml": tostring(errors[0], encoding="unicode"),
                "reason": "The already-failing assertion remains failed; retain the snapshot plugin's additional teardown report as evidence, not a second test identity.",
            }
        )
        suite = parents[id(errors[0])]
        suite.remove(errors[0])
        retained = suite.findall("testcase")
        for attribute, tag in [
            ("errors", "error"),
            ("failures", "failure"),
            ("skipped", "skipped"),
        ]:
            if attribute in suite.attrib:
                suite.attrib[attribute] = str(sum(c.find(tag) is not None for c in retained))
        if "tests" in suite.attrib:
            suite.attrib["tests"] = str(len(retained))
    normalized = path.with_name("junit.normalized-snapshot.xml")
    with normalized.open("xb") as stream:
        stream.write(tostring(tree.getroot(), encoding="utf-8", xml_declaration=True))
    evidence["normalized_sha256"] = hashlib.sha256(normalized.read_bytes()).hexdigest()
    evidence["original_junit_replaced"] = False
    return parse_junit(normalized), evidence
