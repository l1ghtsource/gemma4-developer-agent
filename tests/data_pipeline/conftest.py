from typing import Any

import pytest

from gemma4_agent.data_pipeline.models import Candidate, StageResult


@pytest.fixture
def candidate() -> Candidate:
    return Candidate(
        task_id="owner__repo-1",
        repo="owner/repo",
        family="owner",
        pool="external_dev",
        domain="cli",
        pr_number=1,
        pr_url="https://example.test/pr/1",
        issue_numbers=[2],
        issue_urls=["https://example.test/issues/2"],
        base_commit="a" * 40,
        fix_commit="b" * 40,
        first_fix_at="2026-01-02T00:00:00Z",
        created_at="2026-01-01T00:00:00Z",
        problem_statement="Expected output differs from actual output.",
        problem_sha256="p",
        license_spdx="MIT",
        patch_sha256="gold",
        test_patch_sha256="test",
        production_paths=["package.py"],
        test_paths=["tests/test_x.py"],
    )


@pytest.fixture
def stages() -> list[StageResult]:
    states: dict[str, dict[str, Any]] = {
        "base": {"old": "pass"},
        "test_only": {"old": "pass", "new": "fail"},
        "gold": {"old": "pass", "new": "pass"},
    }
    return [
        StageResult(
            stage=stage,
            repeat=repeat,
            exit_code=1 if stage == "test_only" else 0,
            tests=tests,
            log_sha256="log",
            junit_sha256="xml",
            elapsed_seconds=1,
        )
        for repeat in range(2)
        for stage, tests in states.items()
    ]
