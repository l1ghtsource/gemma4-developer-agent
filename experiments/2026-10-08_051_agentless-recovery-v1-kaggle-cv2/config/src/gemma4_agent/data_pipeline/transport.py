import json
import os
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable
from gemma4_agent.data_pipeline.models import sha256, write_json
from gemma4_agent.data_pipeline.source_batch import SourceBatcher


class PooledGitHub(GitHub):
    def __init__(self, cache: Path, *, token: str, workers: int = 8) -> None:
        super().__init__(cache)
        self.client = httpx.Client(
            base_url="https://api.github.com/",
            proxy=os.environ.get("GEMMA4_GITHUB_API_PROXY"),
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            timeout=httpx.Timeout(60, pool=None),
            follow_redirects=True,
            limits=httpx.Limits(
                max_connections=min(workers, 16), max_keepalive_connections=min(workers, 16)
            ),
        )
        self.lock = threading.Lock()
        self.pause_until = 0.0
        self.pause_reason = ""
        self.requests = 0
        self.cache_hits = 0
        self.source_batcher: SourceBatcher | None = None
        self.graphql_quota: dict[str, Any] = {}
        self.network_failures = 0
        self.errors: Counter[str] = Counter()

    def error_counts(self) -> dict[str, int]:
        with self.lock:
            return dict(self.errors)

    def fetch_task_node(self, fragment: str) -> dict[str, Any] | None:
        with self.lock:
            if self.source_batcher is None:
                self.source_batcher = SourceBatcher(self)
            batcher = self.source_batcher
        return batcher.fetch(fragment)

    def close(self) -> None:
        if self.source_batcher is not None:
            self.source_batcher.close()
        self.client.close()

    def query(self, args: list[str]) -> Any:
        path = self.cache / (sha256(json.dumps(args)) + ".json")
        if path.exists():
            envelope = json.loads(path.read_text())
            if sha256(json.dumps(envelope["response"], sort_keys=True)) != envelope["sha256"]:
                raise ValueError("GitHub cache integrity failure")
            with self.lock:
                self.cache_hits += 1
            return envelope["response"]
        with self.lock:
            if time.time() < self.pause_until:
                raise GitHubUnavailable("GitHub shared quota cooldown", kind="rate_limit")
            self.requests += 1
        try:
            if args[0] == "graphql":
                fields = dict(value.split("=", 1) for value in args[2::2])
                response = self.client.post("graphql", json=fields)
            else:
                response = self.client.get(args[0])
        except httpx.TransportError as error:
            with self.lock:
                self.errors[type(error).__name__] += 1
                self.network_failures += 1
                if self.network_failures >= 3:
                    self.pause_until = max(self.pause_until, time.time() + 30)
                    self.pause_reason = "network"
            raise GitHubUnavailable("GitHub network transport failure", kind="transient") from None
        if response.is_error:
            with self.lock:
                self.errors[f"HTTP_{response.status_code}"] += 1
        try:
            data = response.json()
        except ValueError:
            raise GitHubUnavailable("GitHub non-JSON response", kind="transient") from None
        message = str(data.get("message", "")) if isinstance(data, dict) else ""
        errors = data.get("errors", []) if isinstance(data, dict) else []
        if errors:
            with self.lock:
                self.errors["graphql_error"] += 1
        if (
            response.status_code == 429
            or (
                response.status_code == 403
                and ("rate limit" in message.lower() or "abuse" in message.lower())
            )
            or any("rate limit" in str(error).lower() for error in errors)
        ):
            reset = (
                float(response.headers.get("x-ratelimit-reset", "0"))
                if response.headers.get("x-ratelimit-remaining") == "0"
                else 0
            )
            delay = float(response.headers.get("retry-after", "60"))
            with self.lock:
                self.pause_until = max(self.pause_until, time.time() + delay, reset + 5)
                self.pause_reason = "rate_limit"
            raise GitHubUnavailable("GitHub shared quota cooldown", kind="rate_limit")
        if response.status_code == 404 or (
            errors and all(error.get("type") == "NOT_FOUND" for error in errors)
        ):
            raise GitHubUnavailable("GitHub reference not found", kind="not_found")
        if response.status_code >= 500 or any(error.get("type") == "INTERNAL" for error in errors):
            raise GitHubUnavailable("GitHub server failure", kind="transient")
        if response.status_code in (401, 403):
            raise GitHubUnavailable("GitHub authentication or permission failure", kind="auth")
        if response.is_error or errors:
            raise GitHubUnavailable("GitHub request rejected", kind="request")
        with self.lock:
            self.network_failures = 0
            if time.time() >= self.pause_until:
                self.pause_until = 0
                self.pause_reason = ""
        with self.lock:
            if isinstance(data, dict) and isinstance(data.get("data"), dict):
                quota = data["data"].get("rateLimit")
                if quota:
                    self.graphql_quota = quota
        write_json(
            path,
            {
                "args": args,
                "response": data,
                "sha256": sha256(json.dumps(data, sort_keys=True)),
                "fetched_at_unix": time.time(),
            },
        )
        return data


def github_token() -> str:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    result = subprocess.run(
        ["gh", "auth", "token"], capture_output=True, text=True, timeout=15, check=False
    )
    if result.returncode or not result.stdout.strip():
        raise GitHubUnavailable("GitHub authentication required", kind="auth")
    return result.stdout.strip()
