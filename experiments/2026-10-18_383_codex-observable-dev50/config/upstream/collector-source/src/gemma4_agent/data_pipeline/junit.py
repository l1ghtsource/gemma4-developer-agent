import re
from pathlib import Path
from typing import Literal

from defusedxml import ElementTree

from gemma4_agent.data_pipeline.models import StageResult

Status = Literal["pass", "fail", "error", "skip"]


def parse_junit(path: Path) -> dict[str, Status]:
    tree = ElementTree.parse(path)
    result: dict[str, Status] = {}
    for case in tree.iter("testcase"):
        key = "::".join((case.get("file", ""), case.get("classname", ""), case.get("name", "")))
        if not case.get("name") or key in result:
            raise ValueError("JUnit has missing or duplicate test identities")
        if case.find("error") is not None:
            status = "error"
        elif (failure := case.find("failure")) is not None:
            details = failure.get("message", "") + (failure.text or "")
            status = (
                "error"
                if re.search(r"\b(?:ImportError|ModuleNotFoundError)\b", details)
                else "fail"
            )
        elif case.find("skipped") is not None:
            status = "skip"
        else:
            status = "pass"
        result[key] = status
    if not result:
        raise ValueError("JUnit contains no tests")
    for suite in tree.iter("testsuite"):
        if (
            "tests" in suite.attrib
            and not suite.findall("testsuite")
            and int(suite.attrib["tests"]) != len(suite.findall("testcase"))
        ):
            raise ValueError("JUnit test counters differ from recorded test cases")
    return result


def acceptance(stages: list[StageResult], repeats: int) -> tuple[list[str], list[str], list[str]]:
    reasons = []
    if len(stages) != repeats * 3:
        return ["incomplete_stages"], [], []
    by_stage = {
        stage: [row for row in stages if row.stage == stage]
        for stage in ("base", "test_only", "gold")
    }
    for stage, rows in by_stage.items():
        if len(rows) != repeats or {r.repeat for r in rows} != set(range(repeats)):
            return ["incomplete_repeats"], [], []
        if any(not r.tests for r in rows):
            reasons.append(f"{stage}_empty_tests")
        if any(r.tests != rows[0].tests or r.exit_code != rows[0].exit_code for r in rows[1:]):
            reasons.append(f"{stage}_unstable_repeats")
        if any("error" in r.tests.values() for r in rows):
            reasons.append(f"{stage}_collection_or_runtime_error")
    base, test, gold = (by_stage[s][0] for s in ("base", "test_only", "gold"))
    if base.exit_code != 0 or any(s in {"fail", "error"} for s in base.tests.values()):
        reasons.append("base_suite_not_clean")
    if test.exit_code != 1:
        reasons.append("baseline_not_functional_pytest_failure")
    if gold.exit_code != 0 or any(s in {"fail", "error"} for s in gold.tests.values()):
        reasons.append("gold_suite_not_clean")
    f2p = sorted(
        key
        for key, status in test.tests.items()
        if status == "fail" and gold.tests.get(key) == "pass"
    )
    p2p = sorted(key for key, status in base.tests.items() if status == "pass")
    if not f2p:
        reasons.append("no_functional_fail_to_pass")
    if not p2p:
        reasons.append("no_predeclared_pass_to_pass")
    if any(
        test.tests.get(key) not in {"pass", "fail"} or gold.tests.get(key) != "pass" for key in p2p
    ):
        reasons.append("existing_pass_to_pass_regression_or_removal")
    skips = {key for key, status in base.tests.items() if status == "skip"}
    if any(status == "skip" and key not in skips for key, status in gold.tests.items()):
        reasons.append("new_required_test_skipped")
    if any(key not in gold.tests for key in test.tests):
        reasons.append("test_disappears_after_gold")
    return sorted(set(reasons)), f2p, p2p
