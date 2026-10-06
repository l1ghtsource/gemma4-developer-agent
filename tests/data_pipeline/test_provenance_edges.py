from gemma4_agent.data_pipeline.dedup import duplicate_edges
from gemma4_agent.data_pipeline.models import Candidate
from gemma4_agent.data_pipeline.quality import historical_problem


def test_same_issue_number_in_distinct_repositories_is_not_a_chain(candidate: Candidate) -> None:
    other = candidate.model_copy(
        update={
            "task_id": "owner__other-2",
            "repo": "owner/other",
            "issue_urls": ["https://example.test/other/2"],
            "base_commit": "other",
            "patch_sha256": "other",
            "test_patch_sha256": "other",
            "problem_statement": "A parser incorrectly recognizes nested brackets in a grammar.",
        }
    )
    assert duplicate_edges([candidate, other], 0.85) == []


def test_title_events_are_ordered_by_timestamp() -> None:
    issue = {
        "title": "Latest solution title",
        "body": "Expected output differs from actual output.",
        "createdAt": "2026-01-01T00:00:00Z",
        "lastEditedAt": None,
        "renames": [
            {"createdAt": "2026-04-01T00:00:00Z", "previousTitle": "Middle title"},
            {"createdAt": "2026-03-01T00:00:00Z", "previousTitle": "Original issue"},
        ],
    }
    assert historical_problem([issue], "2026-02-01T00:00:00Z", 40).startswith("Original issue")
