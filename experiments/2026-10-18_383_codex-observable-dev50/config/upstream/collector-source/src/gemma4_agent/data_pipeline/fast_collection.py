import fcntl
import json
import os
import shutil
import sqlite3
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.activity import activity
from gemma4_agent.data_pipeline.collection import collection_report, freeze, normalize
from gemma4_agent.data_pipeline.github import GitHubUnavailable
from gemma4_agent.data_pipeline.hydration import TaskGitHub
from gemma4_agent.data_pipeline.models import PipelineConfig, Repository, sha256, write_json
from gemma4_agent.data_pipeline.quality import Quarantine
from gemma4_agent.data_pipeline.transport import PooledGitHub, github_token


class WorkQueue:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.db = sqlite3.connect(root / "work.sqlite3")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, repo TEXT, "
            "row TEXT, state TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0, "
            "due REAL DEFAULT 0, error TEXT)"
        )
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(jobs)")}
        if "priority" not in columns:
            self.db.execute("ALTER TABLE jobs ADD COLUMN priority INTEGER DEFAULT 1000000000")
        self.db.execute("CREATE INDEX IF NOT EXISTS scheduling ON jobs(state,priority,due)")
        self.db.execute("CREATE INDEX IF NOT EXISTS repository_jobs ON jobs(repo)")
        self.db.execute("UPDATE jobs SET state='pending' WHERE state='running'")
        self.db.commit()

    def seed(self, config: PipelineConfig, budget: int) -> None:
        terminal = len(list((self.root / "status").glob("*.json")))
        remaining = max(0, budget - terminal)
        for repo in sorted(config.repositories, key=lambda r: sha256(r.repo.lower())):
            if repo.pool != "external_dev":
                continue
            path = self.root / "pr-index" / (repo.repo.replace("/", "__") + ".json")
            if not path.exists():
                continue
            index = json.loads(path.read_text())
            if index["repo"] != repo.repo or index["pool"] != repo.pool:
                raise ValueError("PR index does not match frozen pool")
            metadata_path = (
                self.root.parent / "repositories" / (repo.repo.lower().replace("/", "__") + ".json")
            )
            size = 1000000000
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                if metadata["pool"] != repo.pool:
                    raise ValueError("Discovery metadata pool mismatch")
                size = int(metadata["metadata"]["diskUsage"])
            self.db.execute("UPDATE jobs SET priority=? WHERE repo=?", (size, repo.repo))
            for row in index["rows"]:
                task = repo.repo.replace("/", "__") + "-" + str(row["number"])
                if (self.root / "status" / (task + ".json")).exists():
                    self.db.execute("UPDATE jobs SET state='done' WHERE id=?", (task,))
                    continue
                if remaining <= 0:
                    continue
                self.db.execute(
                    "INSERT OR IGNORE INTO jobs(id,repo,row,priority) VALUES(?,?,?,?)",
                    (task, repo.repo, json.dumps(row), size),
                )
                remaining -= 1
        self.db.commit()

    def claim(self, busy: set[str]) -> tuple[str, str, dict[str, Any]] | None:
        rows = self.db.execute(
            "SELECT id,repo,row FROM jobs WHERE state='pending' AND due<=? "
            "ORDER BY priority/10240,attempts,priority,rowid",
            (time.time(),),
        )
        for task, repo, payload in rows:
            if repo in busy:
                continue
            self.db.execute(
                "UPDATE jobs SET state='running',attempts=attempts+1 WHERE id=?", (task,)
            )
            self.db.commit()
            return task, repo, json.loads(payload)
        return None

    def finish(self, task: str, record: dict[str, Any]) -> None:
        write_json(self.root / "status" / (task + ".json"), record)
        self.db.execute("UPDATE jobs SET state='done',error=NULL WHERE id=?", (task,))
        self.db.commit()

    def retry(self, task: str, error: str, *, pause_until: float = 0) -> None:
        attempts = self.db.execute("SELECT attempts FROM jobs WHERE id=?", (task,)).fetchone()[0]
        due = max(pause_until, time.time() + min(300, 2 ** min(attempts, 8)))
        self.db.execute(
            "UPDATE jobs SET state='pending',due=?,error=? WHERE id=?", (due, error, task)
        )
        self.db.commit()

    def block(self, task: str, error: str) -> None:
        self.db.execute("UPDATE jobs SET state='blocked',error=? WHERE id=?", (error, task))
        self.db.commit()

    def counts(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT state,count(*) FROM jobs GROUP BY state"))

    def close(self) -> None:
        self.db.close()


def process_task(
    api: PooledGitHub,
    repository: Repository,
    row: dict[str, Any],
    config: PipelineConfig,
    root: Path,
) -> dict[str, Any]:
    task = repository.repo.replace("/", "__") + "-" + str(row["number"])
    record: dict[str, Any] = {"task_id": task, "repo": repository.repo, "reasons": []}
    try:
        with activity.phase("source_api"):
            source = TaskGitHub.fetch(api, repository.repo, row["number"])
        candidate = normalize(source, repository, row, source.metadata(), config, root)
        record.update(stage="normalized", candidate_sha256=sha256(candidate.model_dump_json()))
    except Quarantine as error:
        record.update(stage="quarantine", reasons=[str(error)])
    except GitHubUnavailable as error:
        if error.kind != "not_found":
            raise
        record.update(stage="quarantine", reasons=["source_unavailable"])
    return record


def fast_collect(
    config: PipelineConfig,
    root: Path,
    *,
    max_tasks: int,
    workers: int = 128,
    api: PooledGitHub | None = None,
) -> dict[str, Any]:
    if not 1 <= workers <= 128 or max_tasks < 1:
        raise ValueError("Require 1..128 workers and a positive total task budget")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "collector.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another collector owns this output") from None
        freeze(config, root)
        # The supervisor has terminated the previous worker's entire process group.
        # This exclusive collector lease also covers its private bare Git caches.
        if os.environ.get("GEMMA4_MINER_SUPERVISED") == "1":
            for stale_lock in (root / "git").rglob("*.lock"):
                stale_lock.unlink()
        queue = WorkQueue(root)
        owned_api = api is None
        if api is None:
            api = PooledGitHub(root / "github-cache", token=github_token(), workers=workers)
        profiles = {r.repo: r for r in config.repositories}
        start = time.time()
        last_report = 0.0
        futures: dict[Future[dict[str, Any]], tuple[str, str]] = {}
        try:
            queue.seed(config, max_tasks)
            totals = collection_report(root)
            reasons = Counter(totals["reasons"])
            by_repo = Counter(totals["by_repo"])
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while True:
                    busy = {repo for _, repo in futures.values()}
                    storage_ready = shutil.disk_usage(root).free >= 5 * 1024**3
                    while (
                        len(futures) < workers and storage_ready and time.time() >= api.pause_until
                    ):
                        job = queue.claim(busy)
                        if job is None:
                            break
                        task, repo, row = job
                        busy.add(repo)
                        futures[
                            pool.submit(process_task, api, profiles[repo], row, config, root)
                        ] = (task, repo)
                    if time.time() - last_report >= 5:
                        report = {**totals, "reasons": dict(reasons), "by_repo": dict(by_repo)}
                        report.update(
                            **activity.report(),
                            workers=workers,
                            storage_paused=not storage_ready,
                            active=len(futures),
                            queue=queue.counts(),
                            api_requests=api.requests,
                            api_errors=api.error_counts(),
                            graphql_quota=api.graphql_quota,
                            cache_hits=api.cache_hits,
                            elapsed_seconds=round(time.time() - start, 1),
                            heartbeat_unix=time.time(),
                            api_pause_until=api.pause_until,
                            api_pause_reason=api.pause_reason,
                        )
                        write_json(root / "miner-status.json", report)
                        last_report = time.time()
                    if not futures and not queue.counts().get("pending", 0):
                        break
                    done, _ = (
                        wait(futures, timeout=1, return_when=FIRST_COMPLETED)
                        if futures
                        else (set(), set())
                    )
                    if not futures:
                        time.sleep(1)
                    for future in done:
                        task, _ = futures.pop(future)
                        try:
                            record = future.result()
                        except GitHubUnavailable as error:
                            if error.kind in {"transient", "rate_limit", "unknown"}:
                                queue.retry(task, error.kind, pause_until=api.pause_until)
                            else:
                                queue.block(task, error.kind)
                            print(
                                json.dumps(
                                    {
                                        "task_id": task,
                                        "stage": "retry_or_blocked",
                                        "kind": error.kind,
                                    }
                                ),
                                flush=True,
                            )
                        except Exception as error:
                            queue.block(task, type(error).__name__)
                            print(
                                json.dumps(
                                    {
                                        "task_id": task,
                                        "stage": "blocked",
                                        "error_type": type(error).__name__,
                                    }
                                ),
                                flush=True,
                            )
                        else:
                            queue.finish(task, record)
                            totals["listed"] += 1
                            key = "normalized" if record["stage"] == "normalized" else "quarantined"
                            totals[key] += 1
                            reasons.update(record["reasons"])
                            by_repo.update([record["repo"]])
                            print(json.dumps(record), flush=True)
            result = collection_report(root)
            result.update(
                queue=queue.counts(),
                workers=workers,
                api_requests=api.requests,
                elapsed_seconds=round(time.time() - start, 1),
            )
            write_json(
                root / "miner-status.json",
                {**result, "status": "complete", "heartbeat_unix": time.time()},
            )
            return result
        finally:
            queue.close()
            if owned_api:
                api.close()
