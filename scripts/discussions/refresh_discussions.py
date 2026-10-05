#!/usr/bin/env python3
import argparse
import hashlib
import importlib.metadata
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv
from kagglesdk.competitions.types.competition_api_service import (
    ApiListCompetitionTopicsRequest,
    TopicListSortBy,
)
from kagglesdk.discussions.types.discussions_api_service import (
    ApiGetTopicRequest,
    ApiListCommentsRequest,
)
from kagglesdk.kaggle_client import KaggleClient


class SourceRecord(Protocol):
    def to_dict(self, ignore_defaults: bool = False) -> dict[str, Any]: ...


@dataclass(frozen=True)
class TopicPage:
    total_count: int
    topics: Sequence[SourceRecord]


class TopicApi(Protocol):
    def competition_list_topics(self, competition: str, sort_by: str, page: int) -> TopicPage: ...


class CommentApi(Protocol):
    def forums_topic_show(
        self,
        topic_id: int,
        /,
        page_size: int,
        page_token: str | None,
    ) -> tuple[SourceRecord, Sequence[SourceRecord], str]: ...


class SnapshotApi(TopicApi, CommentApi, Protocol):
    """Read-only capabilities needed by the complete snapshot workflow."""


class SdkApi:
    """Small read-only adapter independent of a temporary editable CLI checkout."""

    def __init__(self, client: KaggleClient) -> None:
        self.client = client

    def competition_list_topics(self, competition: str, sort_by: str, page: int) -> TopicPage:
        request = ApiListCompetitionTopicsRequest()
        request.competition_name = competition
        request.sort_by = TopicListSortBy["TOPIC_LIST_SORT_BY_" + sort_by.upper()]
        request.page = page
        response = self.client.competitions.competition_api_client.list_competition_topics(request)
        rows = response.topics or []
        if any(row is None for row in rows):
            raise ValueError("Topic inventory contains a null source object")
        return TopicPage(response.total_count, [row for row in rows if row is not None])

    def forums_topic_show(
        self,
        topic_id: int,
        page_size: int,
        page_token: str | None,
    ) -> tuple[SourceRecord, Sequence[SourceRecord], str]:
        get_request = ApiGetTopicRequest()
        get_request.id = topic_id
        topic = self.client.discussions.discussion_api_client.get_topic(get_request).topic
        if topic is None:
            raise ValueError("Topic response has no source object")
        request = ApiListCommentsRequest()
        request.topic_id = topic_id
        request.page_size = page_size
        if page_token:
            request.page_token = page_token
        response = self.client.discussions.discussion_api_client.list_comments(request)
        rows = response.comments or []
        if any(row is None for row in rows):
            raise ValueError("Comment page contains a null source object")
        return topic, [row for row in rows if row is not None], response.next_page_token or ""


def now() -> str:
    return datetime.now(UTC).isoformat()


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return hashlib.sha256(data).hexdigest()


def retry[T](operation: Callable[[], T]) -> T:
    for attempt in range(5):
        try:
            return operation()
        except Exception as exc:
            if attempt == 4:
                raise
            status = getattr(getattr(exc, "response", None), "status_code", None)
            delay = min(60, 10 * 2**attempt) if status == 429 else 2**attempt
            if status == 429:
                print(json.dumps({"rate_limit": True, "retry_wait_s": delay}), flush=True)
            time.sleep(delay)
    raise RuntimeError("Retry budget exhausted")


def inventory(api: TopicApi, competition: str) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    entries: dict[int, dict[str, Any]] = {}
    total = None
    page = 1
    while True:
        response = retry(
            partial(api.competition_list_topics, competition, sort_by="new", page=page)
        )
        if total is None:
            total = response.total_count
        elif response.total_count != total:
            raise ValueError("Topic inventory changed during pagination; rerun")
        rows = response.topics or []
        if not rows:
            break
        for row in rows:
            value = row.to_dict(ignore_defaults=False)
            if value["id"] in entries:
                raise ValueError("Duplicate topic across inventory pages; rerun")
            entries[value["id"]] = value
        page += 1
        if page > 10000:
            raise ValueError("Unbounded inventory pagination")
    if len(entries) != total:
        raise ValueError("Listed topic count does not match API total")
    return entries, {
        "total_count": total,
        "nonempty_pages": page - 1,
        "empty_terminal_page_checked": True,
    }


def comment_ids(comments: Sequence[dict[str, Any]]) -> set[int]:
    seen = {}

    def visit(comment: dict[str, Any]) -> None:
        iid = comment.get("id")
        if not iid:
            raise ValueError("Comment without an ID")
        # The same comment can appear embedded and separately; compare its own text.
        identity = {k: v for k, v in comment.items() if k != "replies"}
        if iid in seen and seen[iid] != identity:
            raise ValueError("Conflicting duplicate comments")
        seen[iid] = identity
        for reply in comment.get("replies", []) or []:
            visit(reply)

    for comment in comments:
        visit(comment)
    return set(seen)


def fetch_topic(
    api: CommentApi,
    topic_id: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    comments = []
    token = None
    seen_tokens = set()
    pages = 0
    while True:
        topic, rows, next_token = retry(
            partial(api.forums_topic_show, topic_id, page_size=100, page_token=token)
        )
        comments.extend(row.to_dict(ignore_defaults=False) for row in rows)
        pages += 1
        if not next_token:
            break
        if next_token in seen_tokens:
            raise ValueError("Repeated comment page token")
        seen_tokens.add(next_token)
        token = next_token
        if pages > 10000:
            raise ValueError("Unbounded comment pagination")
    value = topic.to_dict(ignore_defaults=False)
    ids = comment_ids(comments)
    return (
        value,
        comments,
        {
            "fetched_at_utc": now(),
            "comment_pages": pages,
            "pagination_exhausted": True,
            "unique_comment_count": len(ids),
            "body_present": bool(value.get("content", "").strip()),
        },
    )


def refresh(api: SnapshotApi, competition: str, out: Path, resume: bool = False) -> bool:
    started = now()
    previous_path = out / "inventory_start.json"
    cached_inventory = (
        {r["id"]: r for r in json.loads(previous_path.read_text())}
        if previous_path.exists()
        else {}
    )
    first, first_stats = inventory(api, competition)
    write_json(out / "inventory_start.json", list(first.values()))
    records: dict[int, dict[str, Any]] = {}

    def collect(iid: int, inventory_row: dict[str, Any]) -> None:
        stats: dict[str, Any]
        try:
            topic, comments, stats = fetch_topic(api, iid)
            stats["topic_sha256"] = write_json(out / str(iid) / "topic.json", topic)
            stats["comments_sha256"] = write_json(out / str(iid) / "comments.json", comments)
            stats["error"] = None
        except Exception as exc:
            # Do not log request headers, URLs with credentials or exception payloads.
            stats = {
                "error": type(exc).__name__,
                "pagination_exhausted": False,
                "body_present": False,
                "fetched_at_utc": now(),
            }
        records[iid] = stats
        stats["listed_metadata"] = inventory_row
        write_json(out / str(iid) / "fetch.json", stats)
        time.sleep(2)
        if len(records) % 10 == 0:
            print(json.dumps({"topics_processed": len(records), "listed": len(first)}), flush=True)

    for iid, row in first.items():
        topic_path = out / str(iid) / "topic.json"
        comments_path = topic_path.with_name("comments.json")
        if resume and topic_path.exists() and comments_path.exists():
            topic = json.loads(topic_path.read_text())
            comments = json.loads(comments_path.read_text())
            count = len(comment_ids(comments))
            fetch_path = topic_path.with_name("fetch.json")
            cached_stats = json.loads(fetch_path.read_text()) if fetch_path.exists() else {}
            cached_row = cached_stats.get("listed_metadata", cached_inventory.get(iid, {}))
            unchanged = all(
                cached_row.get(k) == row.get(k)
                for k in ("id", "title", "commentCount", "lastCommentPostDate")
            )
            if (
                topic.get("content", "").strip()
                and count == row.get("commentCount", 0)
                and unchanged
            ):
                stats = cached_stats or {
                    "fetched_at_utc": datetime.fromtimestamp(
                        topic_path.stat().st_mtime, UTC
                    ).isoformat(),
                    "comment_pages": None,
                    "pagination_exhausted": True,
                    "resume_note": "Recovered complete files from the initial interrupted pull; terminal token was exhausted before writing comments",
                }
                stats.update(
                    {
                        "unique_comment_count": count,
                        "body_present": True,
                        "error": None,
                        "listed_metadata": row,
                        "topic_sha256": hashlib.sha256(topic_path.read_bytes()).hexdigest(),
                        "comments_sha256": hashlib.sha256(comments_path.read_bytes()).hexdigest(),
                    }
                )
                records[iid] = stats
                write_json(fetch_path, stats)
                continue
        collect(iid, row)

    # Reconcile activity during the pull. A stable inventory is required for completeness.
    previous = first
    stable = False
    current, last_stats = first, first_stats
    for _ in range(3):
        current, last_stats = inventory(api, competition)
        changed = [iid for iid, row in current.items() if previous.get(iid) != row]
        if not changed and set(current) == set(previous):
            stable = True
            break
        for iid in changed:
            collect(iid, current[iid])
        previous = current
    final = current
    active_records = {str(iid): records[iid] for iid in final if iid in records}
    missing = sorted(set(final) - set(records))
    failures = [int(iid) for iid, row in active_records.items() if row.get("error")]
    empty_bodies = [int(iid) for iid, row in active_records.items() if not row.get("body_present")]
    count_mismatches = [
        iid
        for iid, row in final.items()
        if not records.get(iid, {}).get("error")
        and records.get(iid, {}).get("unique_comment_count") != row.get("commentCount", 0)
    ]
    complete = stable and not (missing or failures or empty_bodies or count_mismatches)
    manifest = {
        "schema_version": "discussion_snapshot_v1",
        "competition": competition,
        "started_at_utc": started,
        "finished_at_utc": now(),
        "source": "Authenticated Kaggle public API via SDK; full topic content, not CLI field projection",
        "scope": "All topics visible to this account at the stable API inventory; deleted/private content unavailable",
        "client": "Direct kagglesdk adapter; no editable CLI import required",
        "kagglesdk_version": importlib.metadata.version("kagglesdk"),
        "inventory_start": first_stats,
        "inventory_end": last_stats,
        "inventory_stable": stable,
        "api_visible_topics": len(final),
        "fetched_topics": len(active_records),
        "missing_topic_ids": missing,
        "failed_topic_ids": failures,
        "empty_body_topic_ids": empty_bodies,
        "comment_count_mismatch_ids": count_mismatches,
        "unique_comments": sum(r.get("unique_comment_count", 0) for r in active_records.values()),
        "complete_api_visible_snapshot": complete,
        "topics": active_records,
    }
    manifest["index_sha256"] = write_json(out / "index.json", list(final.values()))
    write_json(out / "manifest.json", manifest)
    write_json(Path("about_task/discussions_index.json"), list(final.values()))
    lines = [
        "# Competition discussions",
        "",
        f"Snapshot: {manifest['finished_at_utc']}.",
        "",
        f"API-visible topics: {len(final)}; complete snapshot: {complete}.",
        "",
        f"Coverage and hashes: [{out.name}/manifest.json](discussions_snapshot/{out.name}/manifest.json).",
        "",
        "Original source bodies and nested comments are preserved as JSON data.",
        "",
        "| Topic | Comments | Source | Cached body |",
        "|---|---:|---|---|",
    ]
    for iid, row in final.items():
        title = row["title"].replace("|", "\\|").replace("\n", " ")
        url = f"https://www.kaggle.com/competitions/{competition}/discussion/{iid}"
        lines.append(
            f"| {title} | {row.get('commentCount', 0)} | [Kaggle]({url}) | "
            f"[JSON](discussions_snapshot/{out.name}/{iid}/topic.json) |"
        )
    Path("about_task/discussions_index.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "topics"}, indent=2))
    return complete


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Refresh full Kaggle discussion bodies and nested comments."
    )
    parser.add_argument("--competition", default="gemma-4-developer-agent")
    parser.add_argument(
        "--out", type=Path, default=Path("about_task/discussions_snapshot/2026-10-04")
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete cached topics after checking fresh inventory metadata",
    )
    args = parser.parse_args()
    load_dotenv(".env")
    with KaggleClient() as client:
        return 0 if refresh(SdkApi(client), args.competition, args.out, args.resume) else 2


if __name__ == "__main__":
    raise SystemExit(main())
