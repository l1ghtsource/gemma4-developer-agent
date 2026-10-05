from typing import Any

import pytest

from scripts.discussions import refresh_discussions as snapshot


class SourceObject:
    def __init__(self, value: dict[str, Any]) -> None:
        self.value = value

    def to_dict(self, ignore_defaults: bool = False) -> dict[str, Any]:
        return self.value.copy()


def test_inventory_exhausts_pages_and_checks_total() -> None:
    class Api:
        def __init__(self) -> None:
            self.pages: list[int] = []

        def competition_list_topics(self, competition: str, sort_by: str, page: int):
            self.pages.append(page)
            return snapshot.TopicPage(
                total_count=2,
                topics=[SourceObject({"id": page})] if page <= 2 else [],
            )

    api = Api()
    entries, stats = snapshot.inventory(api, "competition")
    assert set(entries) == {1, 2}
    assert api.pages == [1, 2, 3]
    assert stats["empty_terminal_page_checked"]


@pytest.mark.parametrize("repeat", [True, False], ids=["duplicate-topic", "missing-topic"])
def test_repeated_topic_and_missing_total_are_rejected(repeat: bool) -> None:
    class Api:
        def competition_list_topics(self, competition: str, sort_by: str, page: int):
            return snapshot.TopicPage(
                total_count=2,
                topics=[SourceObject({"id": 1})] if page <= (2 if repeat else 1) else [],
            )

    with pytest.raises(ValueError, match=r"Duplicate topic|does not match API total"):
        snapshot.inventory(Api(), "competition")


def test_comment_pages_nested_replies_and_original_body() -> None:
    class Api:
        def forums_topic_show(self, iid: int, page_size: int, page_token: str | None):
            topic = SourceObject({"id": iid, "content": "Full original body"})
            if page_token is None:
                return (
                    topic,
                    [
                        SourceObject(
                            {"id": 1, "content": "Root", "replies": [{"id": 2, "content": "Reply"}]}
                        ),
                    ],
                    "next",
                )
            return topic, [SourceObject({"id": 3, "content": "Second page"})], ""

    topic, _, stats = snapshot.fetch_topic(Api(), 9)
    assert topic["content"] == "Full original body"
    assert stats["comment_pages"] == 2
    assert stats["unique_comment_count"] == 3
    assert stats["pagination_exhausted"]


def test_repeated_comment_token_is_rejected() -> None:
    class Api:
        def forums_topic_show(self, iid: int, page_size: int, page_token: str | None):
            return SourceObject({"id": iid, "content": "Body"}), [], "stuck"

    with pytest.raises(ValueError, match="Repeated comment page token"):
        snapshot.fetch_topic(Api(), 9)


@pytest.mark.parametrize(
    ("comments", "message"),
    [
        ([{"id": 1, "content": "a"}, {"id": 1, "content": "b"}], "Conflicting duplicate"),
        ([{"content": "Missing ID"}], "Comment without an ID"),
    ],
)
def test_conflicting_duplicate_and_missing_comment_id_are_rejected(
    comments: list[dict[str, Any]],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        snapshot.comment_ids(comments)
