import fcntl
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.request
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.collection import assert_no_competition_overlap, freeze
from gemma4_agent.data_pipeline.curation import development_candidates
from gemma4_agent.data_pipeline.dependency_budget import DependencyDeferred, dependency_budget
from gemma4_agent.data_pipeline.dependency_errors import (
    docker_infrastructure_failure,
    transient_dependency_failure,
)
from gemma4_agent.data_pipeline.dependency_gate import (
    environment_implementation_hash,
    environment_inputs_hash,
    held_runtime_tasks,
    per_task_dependencies,
)
from gemma4_agent.data_pipeline.docker_health import DockerRuntime
from gemma4_agent.data_pipeline.image_archive_store import compact_image_archive, shared_pointer
from gemma4_agent.data_pipeline.models import (
    Candidate,
    PipelineConfig,
    Repository,
    Verification,
    sha256,
    write_json,
)
from gemma4_agent.data_pipeline.native_environment import (
    native_debian_repository,
    prepare_native_environment,
    supplemental_dependencies_hash,
)
from gemma4_agent.data_pipeline.runtime_repairs import apply_runtime_repairs
from gemma4_agent.data_pipeline.verification import (
    build_image,
    check_assets,
    execute_stage,
    implementation_hash,
    pinned_base,
    verify_candidate,
)

MODULE_PACKAGES = {
    "pydantic": "pydantic",
    "h5py": "h5py",
    "click": "click",
    "starlette": "starlette",
    "dotenv": "python-dotenv",
    "boto3": "boto3",
    "onnxscript": "onnxscript",
    "psycopg": "psycopg[binary]",
    "psycopg2": "psycopg2-binary",
    "yaml": "PyYAML",
    "dateutil": "python-dateutil",
    "PIL": "Pillow",
    "cv2": "opencv-python-headless",
    "freezegun": "freezegun",
    "parameterized": "parameterized",
    "hypothesis": "hypothesis",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "pytest_mock": "pytest-mock",
    "pytest_asyncio": "pytest-asyncio",
    "pytest_cov": "pytest-cov",
    "pytest_benchmark": "pytest-benchmark",
    "pytest_timeout": "pytest-timeout",
    "requests_mock": "requests-mock",
    "responses": "responses",
    "toml": "toml",
    "tomli": "tomli",
    "tomli_w": "tomli-w",
    "bs4": "beautifulsoup4",
    "lxml": "lxml",
    "jinja2": "Jinja2",
    "markupsafe": "MarkupSafe",
    "babel": "Babel",
    "trio": "trio",
    "anyio": "anyio",
    "httpx": "httpx",
    "aiohttp": "aiohttp",
    "pytest_httpserver": "pytest-httpserver",
    "django": "Django",
    "sqlalchemy": "SQLAlchemy",
    "homeassistant": "homeassistant",
    "flask": "Flask",
    "pytest_django": "pytest-django",
    "pytest_trio": "pytest-trio",
    "mock": "mock",
    "setuptools_scm": "setuptools-scm",
    "hatch_vcs": "hatch-vcs",
    "editables": "editables",
    "torch": "torch",
    "torchvision": "torchvision",
    "torchaudio": "torchaudio",
    "poetry": "poetry-core",
    "flake8": "flake8",
    "pycodestyle": "pycodestyle",
    "pyflakes": "pyflakes",
    "pylint": "pylint",
    "astroid": "astroid",
    "pytest_check": "pytest-check",
    "pytest_subtests": "pytest-subtests",
    "pytest_lazyfixture": "pytest-lazy-fixture",
    "coverage": "coverage",
    "pytz": "pytz",
    "requests": "requests",
    "voluptuous": "voluptuous",
    "sympy": "sympy",
    "matplotlib": "matplotlib",
    "moto": "moto",
    "rtree": "rtree",
    "flask_sqlalchemy": "Flask-SQLAlchemy",
    "vcr": "vcrpy",
    "llvmlite": "llvmlite",
    "redis": "redis",
    "openai": "openai",
    "flaky": "flaky",
    "transformers": "transformers",
    "absl": "absl-py",
    "pygame": "pygame",
    "sanic_routing": "sanic-routing",
    "curl_cffi": "curl-cffi",
    "polars": "polars",
    "toposort": "toposort",
    "argcomplete": "argcomplete",
    "zeroconf": "zeroconf",
    "xarray": "xarray",
    "tensorflow": "tensorflow",
    "jsonschema": "jsonschema",
    "dj_database_url": "dj-database-url",
    "pyarrow": "pyarrow",
    "colorama": "colorama",
    "falcon": "falcon",
    "quart": "quart",
    "black": "black",
    "omegaconf": "omegaconf",
    "aioshelly": "aioshelly",
    "delta": "delta-spark",
    "petab": "petab",
    "flask_cors": "Flask-Cors",
    "eth_tester": "eth-tester",
    "msgspec": "msgspec",
    "tree_sitter_languages": "tree-sitter-languages",
    "patchright": "patchright",
    "lightning": "lightning",
    "skimage": "scikit-image",
    "sksurv": "scikit-survival",
    "testcontainers": "testcontainers",
    "litellm": "litellm",
    "anthropic": "anthropic",
    "rdkit": "rdkit",
    "tzlocal": "tzlocal",
    "networkx": "networkx",
    "ruamel": "ruamel.yaml",
    "sanic_testing": "sanic-testing",
    "hjson": "hjson",
    "onnxruntime": "onnxruntime",
    "shapely": "shapely",
    "jwt": "PyJWT",
    "tzdata": "tzdata",
    "fasteners": "fasteners",
    "diffusers": "diffusers",
    "qtpy": "QtPy",
    "docformatter": "docformatter",
    "httpretty": "httpretty",
    "statsmodels": "statsmodels",
    "websockets": "websockets",
    "neo4j": "neo4j",
    "cryptography": "cryptography",
    "phonenumbers": "phonenumbers",
    "duckdb": "duckdb",
    "injector": "injector",
    "huggingface_hub": "huggingface-hub",
    "dj_email_url": "dj-email-url",
    "django_cache_url": "django-cache-url",
    "rest_framework": "djangorestframework",
    "django_filters": "django-filter",
    "cirq": "cirq-core",
    "multidict": "multidict",
    "slugify": "python-slugify",
    "psutil": "psutil",
    "email_validator": "email-validator",
    "pydantic_ai": "pydantic-ai",
    "decorator": "decorator",
    "webob": "WebOb",
    "netCDF4": "netCDF4",
    "Crypto": "pycryptodome",
    "browserforge": "browserforge",
    "google.genai": "google-genai",
    "google.generativeai": "google-generativeai",
    "google.cloud.storage": "google-cloud-storage",
    "google.cloud.bigquery": "google-cloud-bigquery",
    "google.protobuf": "protobuf",
    "azure.identity": "azure-identity",
    "azure.storage.blob": "azure-storage-blob",
}
TERMINAL = {"native_accepted", "functional_quarantine", "environment_blocked", "internal_error"}
INFRASTRUCTURE_RETRY_DETAIL = "Retry after transient environment infrastructure failure"


def environment_failure_state(error: Exception, attempts: int, limit: int) -> str:
    message = str(error).lower()
    if transient_dependency_failure(error):
        return "pending"
    impossible_resolution = "dependency_resolution_failed:" in message and (
        "no solution found" in message or "unsatisfiable" in message
    )
    if impossible_resolution or attempts >= limit:
        return "environment_blocked"
    return "pending"


def maintain_builder_cache(output: Path) -> None:
    started = time.time()
    retry_image_cleanup(output)
    available_gib = shutil.disk_usage(output).free / 1024**3
    reserved_space = "20GB" if available_gib < 350 else "80GB"
    try:
        result = subprocess.run(
            ["docker", "builder", "prune", "--force", "--keep-storage", reserved_space],
            capture_output=True,
            text=True,
            timeout=180,
        )
        record = {"returncode": result.returncode, "log": result.stdout + result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        record = {"returncode": None, "error": f"{type(error).__name__}: {error}"}
    write_json(
        output / "last-cache-maintenance.json",
        {
            **record,
            "docker_host": os.environ["DOCKER_HOST"],
            "started": started,
            "finished": time.time(),
            "available_gib": available_gib,
            "reserved_space": reserved_space,
        },
    )


class PackageNetwork:
    def __init__(self, proxy: str) -> None:
        self.proxy = proxy
        self.lock = threading.Lock()
        self.checked = 0.0
        self.available = False
        self.initialized = threading.Event()

    def healthy(self) -> bool:
        if not self.lock.acquire(blocking=False):
            if not self.checked:
                self.initialized.wait(timeout=46)
            return self.available
        try:
            if time.monotonic() - self.checked < 60:
                return self.available
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": self.proxy}))
            try:
                with opener.open("https://pypi.org/pypi/pip/25.3/json", timeout=45) as response:
                    self.available = response.status == 200
            except OSError:
                self.available = False
            self.checked = time.monotonic()
            return self.available
        finally:
            self.initialized.set()
            self.lock.release()

    def report(self) -> dict[str, Any]:
        return {
            "status": "ready" if self.available else "waiting_for_package_network",
            "checking": self.lock.locked(),
            "last_checked_age_seconds": round(time.monotonic() - self.checked, 1)
            if self.checked
            else None,
            "queue_preserved": True,
        }


class VerificationQueue:
    def __init__(self, path: Path) -> None:
        self.path = path
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs (task_id TEXT PRIMARY KEY, candidate_hash TEXT NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, result_path TEXT, detail TEXT, updated REAL NOT NULL, priority INTEGER NOT NULL DEFAULT 0)"
            )
            if "priority" not in {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN priority INTEGER NOT NULL DEFAULT 0")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
            for name, kind in {
                "ready_after": "REAL",
                "deferrals": "INTEGER",
                "budget_deferrals": "INTEGER",
                "infrastructure_deferrals": "INTEGER",
            }.items():
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind} NOT NULL DEFAULT 0")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=60)
        try:
            db.row_factory = sqlite3.Row
            with db:
                yield db
        finally:
            db.close()

    def add(self, candidate: Candidate, *, priority: int = 0) -> None:
        if not re.fullmatch(r"[\w.-]+__[\w.-]+-\d+", candidate.task_id):
            raise ValueError("Invalid candidate task ID")
        digest = sha256(candidate.model_dump_json())
        with self.connect() as db:
            prior = db.execute(
                "SELECT candidate_hash FROM jobs WHERE task_id=?", (candidate.task_id,)
            ).fetchone()
            if prior and prior["candidate_hash"] != digest:
                raise ValueError("Queue candidate changed")
            db.execute(
                "INSERT OR IGNORE INTO jobs(task_id,candidate_hash,state,updated) VALUES(?,?,?,?)",
                (candidate.task_id, digest, "pending", time.time()),
            )
            db.execute("UPDATE jobs SET priority=? WHERE task_id=?", (priority, candidate.task_id))

    def recover(self) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET state='pending',detail='Recovered interrupted worker' WHERE state='running'"
            )

    def retry_environments(self, task_ids: set[str] | None = None) -> None:
        query = (
            "UPDATE jobs SET state='pending',ready_after=0,deferrals=0,"
            "budget_deferrals=0,infrastructure_deferrals=0 "
            "WHERE state IN ('pending','environment_blocked','internal_error')"
        )
        with self.connect() as db:
            if task_ids is None:
                db.execute(query)
            else:
                selected = sorted(task_ids)
                for start in range(0, len(selected), 500):
                    batch = selected[start : start + 500]
                    db.execute(
                        query + " AND task_id IN (" + ",".join("?" for _ in batch) + ")", batch
                    )

    def claim(
        self,
        excluded_task_ids: set[str] | None = None,
        *,
        lane: str = "all",
        preferred_task_ids: set[str] | None = None,
    ) -> dict[str, Any] | None:
        if lane not in {"all", "normal", "slow"}:
            raise ValueError("Invalid verification queue lane")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            excluded = sorted(excluded_task_ids or set())
            preferred = sorted(preferred_task_ids or set())
            restriction = (
                (" AND task_id NOT IN (" + ",".join("?" for _ in excluded) + ")")
                if excluded
                else ""
            )
            row = db.execute(
                "SELECT * FROM jobs WHERE state='pending' AND ready_after<=?"
                + (
                    " AND budget_deferrals=0 AND infrastructure_deferrals<3"
                    if lane == "normal"
                    else ""
                )
                + restriction
                + (
                    " ORDER BY (budget_deferrals>0 OR infrastructure_deferrals>=3) DESC,"
                    if lane == "slow"
                    else " ORDER BY "
                )
                + (
                    "(task_id IN (" + ",".join("?" for _ in preferred) + ")) DESC,"
                    if preferred
                    else ""
                )
                + "attempts,priority,task_id LIMIT 1",
                [time.time(), *excluded, *preferred],
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE jobs SET state='running',attempts=attempts+1,updated=? WHERE task_id=?",
                (time.time(), row["task_id"]),
            )
            return dict(row, attempts=row["attempts"] + 1)

    def defer(self, task_id: str, reason: str, result_path: Path) -> None:
        with self.connect() as db:
            row = db.execute("SELECT deferrals FROM jobs WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                raise ValueError("Unknown deferred task")
            delay = min(
                3600 if reason == "time_budget" else 300,
                (300 if reason == "time_budget" else 30) * 2 ** min(row["deferrals"], 4),
            )
            db.execute(
                "UPDATE jobs SET state='pending',ready_after=?,deferrals=deferrals+1,"
                "budget_deferrals=budget_deferrals+?,result_path=?,detail=?,updated=? WHERE task_id=?",
                (
                    time.time() + delay,
                    int(reason == "time_budget"),
                    str(result_path),
                    "Deferred dependency preparation: " + reason,
                    time.time(),
                    task_id,
                ),
            )

    def finish(self, task_id: str, state: str, result_path: Path | None, detail: str) -> None:
        if state not in TERMINAL | {"pending"}:
            raise ValueError("Invalid queue outcome")
        with self.connect() as db:
            row = db.execute(
                "SELECT infrastructure_deferrals FROM jobs WHERE task_id=?", (task_id,)
            ).fetchone()
            if row is None:
                raise ValueError("Unknown completed task")
            infrastructure_failure = state == "pending" and (
                detail == INFRASTRUCTURE_RETRY_DETAIL
                or transient_dependency_failure(RuntimeError(detail))
            )
            retries = row["infrastructure_deferrals"] + 1 if infrastructure_failure else 0
            now = time.time()
            ready_after = (
                now + min(3600, 60 * 2 ** min(retries - 1, 6)) if infrastructure_failure else 0
            )
            db.execute(
                "UPDATE jobs SET state=?,result_path=?,detail=?,updated=?,ready_after=?,"
                "infrastructure_deferrals=? WHERE task_id=?",
                (
                    state,
                    str(result_path) if result_path else None,
                    detail,
                    now,
                    ready_after,
                    retries,
                    task_id,
                ),
            )

    def rows(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM jobs ORDER BY task_id")]

    def report(self) -> dict[str, Any]:
        with self.connect() as db:
            counts = {
                r["state"]: r["n"]
                for r in db.execute("SELECT state,COUNT(*) n FROM jobs GROUP BY state")
            }
            deferred = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE state='pending' AND ready_after>?",
                (time.time(),),
            ).fetchone()[0]
            infrastructure_retries = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE state='pending' AND infrastructure_deferrals>=3"
            ).fetchone()[0]
        total = sum(counts.values())
        unresolved = sum(counts.get(s, 0) for s in {"environment_blocked", "internal_error"})
        return {
            "total": total,
            "states": counts,
            "accounted": sum(counts.get(s, 0) for s in TERMINAL),
            "pending": counts.get("pending", 0),
            "deferred_pending": deferred,
            "infrastructure_retry_pending": infrastructure_retries,
            "running": counts.get("running", 0),
            "complete_attempts": counts.get("pending", 0) == counts.get("running", 0) == 0,
            "complete_execution": counts.get("pending", 0)
            == counts.get("running", 0)
            == unresolved
            == 0,
            "unresolved_environments": unresolved,
            "training_eligible": False,
            "quality_review_required": False,
        }


def retry_changed_environments(
    queue: VerificationQueue, output: Path, code_hash: str, *, legacy_hashes: tuple[str, ...] = ()
) -> int:
    retried = 0
    scope_path = output / "environment-retry-scope.json"
    scope = json.loads(scope_path.read_text()) if scope_path.exists() else {}
    eligible = None
    if scope.get("environment_implementation_sha256") == code_hash:
        task_ids = scope.get("task_ids")
        if not isinstance(task_ids, list) or any(not isinstance(task, str) for task in task_ids):
            raise ValueError("Environment retry scope requires explicit task IDs")
        eligible = set(task_ids)
    for job in queue.rows():
        if job["state"] not in {"environment_blocked", "internal_error"}:
            continue
        if eligible is not None and job["task_id"] not in eligible:
            continue
        receipt = (
            output / "attempts" / job["task_id"] / str(job["attempts"]) / "environment-inputs.json"
        )
        current = environment_inputs_hash(output, job["task_id"], code_hash)
        recorded = json.loads(receipt.read_text()).get("sha256") if receipt.exists() else None
        if recorded == current or any(
            recorded == environment_inputs_hash(output, job["task_id"], legacy)
            for legacy in legacy_hashes
        ):
            continue
        if recorded != current:
            with queue.connect() as db:
                changed = db.execute(
                    "UPDATE jobs SET state='pending',ready_after=0,detail='Retry after dependency or runtime inputs changed',updated=? WHERE task_id=? AND state IN ('environment_blocked','internal_error')",
                    (time.time(), job["task_id"]),
                )
                retried += changed.rowcount
    return retried


def stage_environment_failure(record: Verification) -> bool:
    if not record.image_id or not record.stages:
        return True
    base = [s for s in record.stages if s.stage == "base"]
    return any(s.exit_code != 0 or not s.tests for s in base) or any(
        s.exit_code >= 2 or "error" in s.tests.values() for s in record.stages
    )


def observed_module_packages(text: str) -> set[str]:
    missing = re.findall(
        r"(?:ModuleNotFoundError|ImportError): No module named ['\"]([^'\"]+)", text
    )
    missing += re.findall(r"requires the ([\w.]+) package (?:be |to be )?installed", text)
    imports = re.findall(r"(?m)^\s*(?:E\s+)?import ([\w.]+)", text)
    for parent, names in re.findall(r"(?m)^\s*(?:E\s+)?from ([\w.]+) import ([^\n]+)", text):
        imports.extend(
            parent + "." + name.strip().split()[0]
            for name in names.split(",")
            if re.match(r"\w", name.strip())
        )
    packages = set()
    for module in missing:
        candidates = [module, *(name for name in imports if name.startswith(module + "."))]
        for name in candidates:
            parts = name.split(".")
            for end in range(len(parts), 0, -1):
                package = MODULE_PACKAGES.get(".".join(parts[:end]))
                if package:
                    packages.add(package)
                    break
    return packages


def missing_packages(root: Path, *, baseline_only: bool = False) -> list[str]:
    packages = set()
    logs = [
        *(root / "candidates").glob(
            "*/verification/base-*/run.log" if baseline_only else "*/verification/*/run.log"
        ),
        *(root / "candidates").glob("*/build/build.log"),
    ]
    for log in logs:
        text = log.read_text()
        if "Unknown config option: timeout" in text:
            packages.add("pytest-timeout")
        if "unrecognized arguments: --dist" in text or "unrecognized arguments: -n" in text:
            packages.add("pytest-xdist")
        if "Unknown config option: trio_mode" in text:
            packages.add("pytest-trio")
        if "Unknown config option: asyncio_mode" in text:
            packages.add("pytest-asyncio")
        for fixture, package in {
            "mocker": "pytest-mock",
            "session_mocker": "pytest-mock",
            "module_mocker": "pytest-mock",
            "class_mocker": "pytest-mock",
            "package_mocker": "pytest-mock",
            "settings": "pytest-django",
            "django_db_setup": "pytest-django",
            "fs": "pyfakefs",
            "httpserver": "pytest-httpserver",
            "benchmark": "pytest-benchmark",
        }.items():
            if re.search(r"fixture ['\"]" + fixture + r"['\"] not found", text):
                packages.add(package)
        for tool in re.findall(r"Command `([a-zA-Z0-9_-]+)` not found", text):
            if tool in {"flake8", "mypy", "ruff", "pylint", "black", "isort"}:
                packages.add(tool)
        packages.update(observed_module_packages(text))
    return sorted(packages)


def retire_image(root: Path, candidate: Candidate, output: Path, *, accepted: bool) -> None:
    checkpoint = root / "candidates" / candidate.task_id / "build/image.json"
    if not checkpoint.exists():
        return
    image = json.loads(checkpoint.read_text())
    tag = image["tag"]
    if not tag.startswith("gemma4-data:" + candidate.task_id.lower() + "-"):
        raise ValueError("Image is outside the current miner task")
    if accepted:
        archive = (
            output
            / "image-archives"
            / (candidate.task_id + "-" + image["image_id"][7:19] + ".tar.gz")
        )
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists() and not shared_pointer(archive).exists():
            partial = archive.with_suffix(".partial")
            with (
                partial.open("wb") as target,
                gzip.GzipFile(fileobj=target, mode="wb", compresslevel=1, mtime=0) as compressed,
                subprocess.Popen(
                    ["docker", "image", "save", tag], stdout=subprocess.PIPE, stderr=subprocess.PIPE
                ) as process,
            ):
                assert process.stdout is not None
                shutil.copyfileobj(process.stdout, compressed, length=1024 * 1024)
                _, stderr = process.communicate(timeout=120)
                if process.returncode:
                    raise RuntimeError("Image backup failed: " + stderr.decode()[-500:])
            partial.replace(archive)
        storage_file = output / "shared-image-storage.json"
        storage = json.loads(storage_file.read_text()) if storage_file.exists() else {}
        if storage.get("enabled") and archive.exists() and archive.stat().st_nlink == 1:
            try:
                compact_image_archive(archive, output / "image-store-v1")
            except (OSError, ValueError, RuntimeError, zlib.error) as error:
                write_json(
                    output / "image-compaction-errors" / (candidate.task_id + ".json"),
                    {"archive": str(archive), "error": str(error), "updated": time.time()},
                )
        if archive.exists():
            with archive.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            archive_bytes = archive.stat().st_size
        else:
            pointer = json.loads(shared_pointer(archive).read_text())
            digest, archive_bytes = pointer["sha256"], pointer["bytes"]
        write_json(
            root / "image-archive.json",
            {
                "path": str(archive),
                "sha256": digest,
                "image_id": image["image_id"],
                "tag": tag,
                "bytes": archive_bytes,
            },
        )
    cleanup = output / "image-cleanup" / (sha256(tag) + ".json")
    try:
        subprocess.run(
            ["docker", "image", "rm", tag], check=True, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError) as error:
        write_json(
            cleanup,
            {
                "task_id": candidate.task_id,
                "tag": tag,
                "image_id": image["image_id"],
                "state": "pending",
                "error": str(error),
                "updated": time.time(),
            },
        )
    else:
        cleanup.unlink(missing_ok=True)


def retry_image_cleanup(output: Path) -> None:
    deadline = time.monotonic() + 60
    for receipt in sorted(
        (output / "image-cleanup").glob("*.json"), key=lambda p: p.stat().st_mtime
    ):
        if time.monotonic() >= deadline:
            break
        record = json.loads(receipt.read_text())
        tag, image_id = record["tag"], record["image_id"]
        if not tag.startswith("gemma4-data:" + record["task_id"].lower() + "-") or not re.fullmatch(
            r"sha256:[a-f0-9]{64}", image_id
        ):
            raise ValueError("Invalid miner image cleanup receipt")
        try:
            inspected = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
                capture_output=True,
                text=True,
                timeout=min(10, max(0.1, deadline - time.monotonic())),
            )
            if inspected.returncode:
                if (
                    "no such image" in inspected.stderr.lower()
                    or "no such object" in inspected.stderr.lower()
                ):
                    receipt.unlink(missing_ok=True)
                    continue
                raise RuntimeError(inspected.stderr)
            if inspected.stdout.strip() != image_id:
                # A later recipe may reuse the tag. Never remove the replacement image.
                receipt.unlink(missing_ok=True)
                continue
            subprocess.run(
                ["docker", "image", "rm", tag],
                check=True,
                capture_output=True,
                text=True,
                timeout=min(10, max(0.1, deadline - time.monotonic())),
            )
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            write_json(receipt, {**record, "error": str(error), "updated": time.time()})
        else:
            receipt.unlink(missing_ok=True)


def prepare_candidate(source: Path, root: Path, candidate: Candidate) -> None:
    destination = root / "candidates" / candidate.task_id
    destination.mkdir(parents=True, exist_ok=True)
    for name in [
        "candidate.json",
        "patch.diff",
        "test_patch.diff",
        "snapshot.tgz",
        "issue_sources.json",
    ]:
        origin, target = source / "candidates" / candidate.task_id / name, destination / name
        if target.exists():
            if sha256(origin.read_bytes()) != sha256(target.read_bytes()):
                raise ValueError("Prepared asset changed")
        elif name == "snapshot.tgz":
            os.link(origin, target)
        else:
            shutil.copyfile(origin, target)


def import_prior(
    queue: VerificationQueue, candidates: dict[str, Candidate], prior_roots: list[Path]
) -> None:
    completed = {row["task_id"] for row in queue.rows() if row["state"] in TERMINAL}
    for root in prior_roots:
        for path in sorted((root / "candidates").glob("*/verification.json")):
            task_id = path.parent.name
            candidate = candidates.get(task_id)
            if candidate is None or task_id in completed:
                continue
            if root.name == "verification-v3" and candidate.repo != "more-itertools/more-itertools":
                continue
            record = Verification.model_validate_json(path.read_text())
            if record.candidate_sha256 != sha256(candidate.model_dump_json()):
                raise ValueError("Prior verification has different candidate inputs")
            if stage_environment_failure(record):
                continue
            queue.finish(
                task_id,
                "native_accepted" if record.status == "accepted" else "functional_quarantine",
                path,
                "Prior verification: " + sha256(path.read_bytes()),
            )
            completed.add(task_id)


def process_job(
    candidate: Candidate,
    job: dict[str, Any],
    *,
    source: Path,
    output: Path,
    template: PipelineConfig,
    proxy: str,
    debian: Path,
    max_attempts: int,
    code_hash: str,
    dependency_seconds: float = 300,
    network_available: bool = True,
    environment_code_hash: str | None = None,
    baseline_only: bool = False,
    attempt_root: Path | None = None,
) -> tuple[str, Path, str]:
    root = attempt_root or output / "attempts" / candidate.task_id / str(job["attempts"])
    root.mkdir(parents=True, exist_ok=True)
    extras_path = output / "extra-dependencies" / (candidate.task_id + ".json")
    extras = json.loads(extras_path.read_text()) if extras_path.exists() else []
    with dependency_budget(
        min(1800, dependency_seconds * 2 ** min(job.get("budget_deferrals", 0), 3)),
        network_available=network_available,
    ):
        plan, wheels, pins, native_image, python_version = prepare_native_environment(
            source / "candidates" / candidate.task_id / "snapshot.tgz",
            candidate,
            output=output,
            default_image=template.python_image,
            proxy=proxy,
            extras=extras,
            receipt=root / "dependency-profile.json",
            progress_key=environment_inputs_hash(
                output, candidate.task_id, environment_code_hash or code_hash
            ),
        )
    prepare_candidate(source, root, candidate)
    requirements = sorted(set(plan.requirements + extras))
    write_json(
        root / "environment-plan.json",
        {
            "requirements": requirements,
            "install_paths": plan.install_paths,
            "pytest_args": plan.pytest_args,
            "base_pytest_args": plan.base_pytest_args,
            "metadata_hashes": plan.metadata_hashes,
            "warnings": plan.warnings,
            "kind": "automatically_inferred_not_manually_reviewed",
            "python_version": python_version,
            "python_image": native_image,
            "requires_python": plan.requires_python,
        },
    )
    profile = Repository(
        repo=candidate.repo,
        family=candidate.family,
        pool="external_dev",
        domain=candidate.domain,
        install=pins,
        install_paths=plan.install_paths,
        pytest_args=plan.pytest_args,
        base_pytest_args=plan.base_pytest_args,
    )
    runtime_path = output / "runtime-profiles" / (candidate.task_id + ".json")
    runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
    conda = runtime.pop("conda_repository", None)
    auxiliary_wheels = runtime.pop("auxiliary_wheelhouse", None)
    repository_overrides = runtime.pop("repository", {})
    if set(repository_overrides) - {
        "environment",
        "prepare_commands",
        "pytest_args",
        "base_pytest_args",
        "system_packages",
        "services",
    }:
        raise ValueError("Runtime repository overrides may only change test setup")
    profile = Repository.model_validate({**profile.model_dump(), **repository_overrides})
    config = PipelineConfig.model_validate(
        {
            **template.model_dump(),
            **runtime,
            "repositories": [profile.model_dump()],
            "timeout_seconds": runtime.get("timeout_seconds", 120),
            "python_image": native_image,
        }
    )
    config_hash = freeze(config, root)
    debian = native_debian_repository(output, native_image, debian)
    contexts = {"wheels": str(wheels), "debian": str(debian)}
    if conda:
        contexts["conda"] = str(conda)
    if auxiliary_wheels:
        contexts["auxiliary_wheels"] = str(auxiliary_wheels)
    write_json(root / "build-contexts.json", contexts)
    if baseline_only:
        result_path = root / "baseline-readiness.json"
        try:
            check_assets(candidate, root / "candidates" / candidate.task_id)
            image_id, _ = build_image(candidate, profile, root, config, pinned_base(config, root))
            baseline = execute_stage(candidate, profile, root, config, image_id, "base", 0)
            ready = baseline.exit_code == 0 and "pass" in baseline.tests.values()
            write_json(
                result_path,
                {
                    "task_id": candidate.task_id,
                    "state": "environment_ready" if ready else "environment_unresolved",
                    "baseline": baseline.model_dump(mode="json"),
                    "config_sha256": config_hash,
                    "implementation_sha256": code_hash,
                    "functional_acceptance": False,
                },
            )
            return (
                "environment_ready" if ready else "environment_unresolved",
                result_path,
                "Baseline executed; functional acceptance remains unverified",
            )
        finally:
            retire_image(root, candidate, output, accepted=False)
    record = verify_candidate(
        candidate,
        profile,
        root,
        config,
        pinned_base(config, root),
        duplicate_reason=None,
        config_hash=config_hash,
        code_hash=code_hash,
        stop_unhealthy_base=True,
        stop_invalid_first_repeat=True,
    )
    retire_image(root, candidate, output, accepted=record.status == "accepted")
    result_path = root / "candidates" / candidate.task_id / "verification.json"
    if stage_environment_failure(record):
        transient_logs = list(root.rglob("build.log")) + list(root.rglob("run.log"))
        if any(
            environment_failure_state(RuntimeError(path.read_text(errors="replace")), 1, 1)
            == "pending"
            for path in transient_logs
        ):
            return (
                "pending",
                result_path,
                INFRASTRUCTURE_RETRY_DETAIL,
            )
        if apply_runtime_repairs(
            output, candidate, root, missing_packages(root, baseline_only=True)
        ):
            return (
                "pending",
                result_path,
                "Retry with observed baseline dependency and runtime repairs",
            )
        added = sorted(set(missing_packages(root)) - set(extras))
        if added and (per_task_dependencies(output) or job["attempts"] < max_attempts):
            write_json(extras_path, sorted(set(extras + added)))
            return (
                "pending",
                result_path,
                "Retry with observed missing third-party modules: " + ", ".join(added),
            )
        return "environment_blocked", result_path, json.dumps(record.reasons)
    return (
        ("native_accepted" if record.status == "accepted" else "functional_quarantine"),
        result_path,
        json.dumps(record.reasons),
    )


def wait_for_capacity(output: Path, minimum_free_gib: int, stop: threading.Event) -> bool:
    while not stop.is_set() and not (output / "stop-after-active-jobs").exists():
        available = shutil.disk_usage(output).free
        if available >= minimum_free_gib * 1024**3:
            (output / "capacity-stop.json").unlink(missing_ok=True)
            return True
        write_json(
            output / "capacity-stop.json",
            {
                "reason": "disk_capacity",
                "state": "waiting",
                "minimum_free_gib": minimum_free_gib,
                "available_gib": round(available / 1024**3, 2),
                "automatic_resume": True,
                "queue_preserved": True,
                "updated": time.time(),
            },
        )
        if stop.wait(timeout=10):
            return False
    return False


def run_mass(
    source: Path,
    output: Path,
    dedup: Path,
    *,
    workers: int,
    proxy: str,
    debian: Path,
    prior_roots: list[Path],
    python_image: str,
    max_attempts: int = 3,
    minimum_free_gib: int = 200,
    retry_environments: bool = False,
    dependency_seconds: float = 300,
    slow_workers: int | None = None,
) -> dict[str, Any]:
    if not 1 <= workers <= 64:
        raise ValueError("Mass verification requires 1..64 workers")
    if not 30 <= dependency_seconds <= 1800:
        raise ValueError("Dependency time budget must be 30..1800 seconds")
    slow_workers = min(4, workers - 1) if slow_workers is None else slow_workers
    if not 0 <= slow_workers < workers:
        raise ValueError("Slow workers must leave at least one normal worker")
    if "@sha256:" not in python_image:
        raise ValueError("Mass verification requires an immutable Python image digest")
    if not os.environ.get("DOCKER_HOST", "").endswith("/gemma4-miner/private-docker/docker.sock"):
        raise ValueError("Mass verification requires the dedicated miner Docker daemon on /data")
    output.mkdir(parents=True, exist_ok=True)
    repair_gate = output / "dependency-repair-gate.json"
    rolling_dependencies = per_task_dependencies(output)
    repair = json.loads(repair_gate.read_text()) if repair_gate.exists() else {}
    if repair_gate.exists() and (
        not rolling_dependencies or repair.get("require_baseline_readiness")
    ):
        audit_status = output / "dependency-audit" / "status.json"
        audit = json.loads(audit_status.read_text()) if audit_status.exists() else {}
        if (
            audit.get("phase") != "complete"
            or not isinstance(audit.get("total_tasks"), int)
            or audit.get("total_tasks", 0) <= 0
            or audit.get("states", {}).get("dependencies_ready") != audit.get("total_tasks")
            or audit.get("implementation_sha256") != implementation_hash()
            or repair.get("runtime_blockers")
        ):
            raise ValueError(
                "Mining remains paused until every unfinished dependency profile is ready"
            )
        with closing(sqlite3.connect(output / "queue.sqlite3")) as connection:
            unfinished = connection.execute(
                "SELECT task_id,candidate_hash FROM jobs WHERE state NOT IN "
                "('native_accepted','functional_quarantine') ORDER BY task_id"
            ).fetchall()
        image_file = output / "native-python-images.json"
        image_hash = sha256(image_file.read_bytes()) if image_file.exists() else None
        if (
            audit.get("queue_inputs_sha256") != sha256(json.dumps(unfinished))
            or audit.get("native_python_images_sha256") != image_hash
            or audit.get("extra_dependencies_sha256")
            != supplemental_dependencies_hash(output, [task_id for task_id, _ in unfinished])
        ):
            raise ValueError("Dependency audit inputs changed; mining remains paused")
        if repair.get("require_baseline_readiness"):
            readiness_path = output / "environment-readiness" / "status.json"
            readiness = json.loads(readiness_path.read_text()) if readiness_path.exists() else {}
            if (
                readiness.get("phase") != "complete"
                or readiness.get("total_tasks") != len(unfinished)
                or readiness.get("states", {}).get("environment_ready") != len(unfinished)
                or any(
                    readiness.get(key) != audit.get(key)
                    for key in [
                        "implementation_sha256",
                        "queue_inputs_sha256",
                        "extra_dependencies_sha256",
                        "native_python_images_sha256",
                    ]
                )
            ):
                raise ValueError("Mining remains paused until every unfinished baseline is ready")
    with (output / "runner.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        template = PipelineConfig.model_validate_json((source / "config.json").read_text())
        template = template.model_copy(update={"python_image": python_image})
        assert_no_competition_overlap(template, Path("experiments/_splits/cv_v1/manifest.json"))
        inputs = json.loads((dedup / "dedup-inputs.json").read_text())
        exclusions = json.loads((dedup / "duplicate-exclusions.json").read_text())
        candidates = {
            c.task_id: c for c in development_candidates(source) if c.task_id not in exclusions
        }
        if any(
            inputs["candidate_hashes"].get(c.task_id) != sha256(c.model_dump_json())
            for c in candidates.values()
        ):
            raise ValueError("Candidate changed after corpus deduplication")
        queue = VerificationQueue(output / "queue.sqlite3")
        for candidate in candidates.values():
            queue.add(
                candidate,
                priority=(source / "candidates" / candidate.task_id / "snapshot.tgz")
                .stat()
                .st_size,
            )
        queue.recover()
        import_prior(queue, candidates, prior_roots)
        if retry_environments:
            queue.retry_environments()
        attempt_limits = {row["task_id"]: row["attempts"] + max_attempts for row in queue.rows()}
        launch = {
            "candidate_hashes": {k: sha256(c.model_dump_json()) for k, c in candidates.items()},
            "dedup_inputs_sha256": sha256((dedup / "dedup-inputs.json").read_bytes()),
            "duplicate_exclusions_sha256": sha256(
                (dedup / "duplicate-exclusions.json").read_bytes()
            ),
            "docker_host": os.environ["DOCKER_HOST"],
            "workers": workers,
            "max_attempts": max_attempts,
            "minimum_free_gib": minimum_free_gib,
            "source": str(source),
            "python_image": python_image,
            "training_eligible": False,
        }
        frozen = output / "launch.json"
        if frozen.exists():
            prior_launch = json.loads(frozen.read_text())
            if {k: v for k, v in prior_launch.items() if k != "workers"} != {
                k: v for k, v in launch.items() if k != "workers"
            }:
                raise ValueError("Mass verification inputs changed")
        else:
            write_json(frozen, launch)
        network = PackageNetwork(proxy)
        runtime = DockerRuntime(
            python_image,
            control_storage=Path(value)
            if (value := os.environ.get("GEMMA4_DOCKER_CONTROL_STORAGE"))
            else None,
        )
        preferred_tasks = set()
        for path in (output / "environment-readiness/tasks").glob("*.json"):
            record = json.loads(path.read_text())
            if record.get("state") == "environment_ready" and record.get("task_id") in candidates:
                preferred_tasks.add(record["task_id"])
        code_hash = implementation_hash()
        environment_code_hash = environment_implementation_hash()
        legacy_hashes = []
        for directory in (output / "implementation").glob("*"):
            if not directory.is_dir():
                continue
            try:
                if environment_implementation_hash(directory) == environment_code_hash:
                    legacy_hashes.append(directory.name)
            except (OSError, ValueError, SyntaxError, StopIteration):
                continue
        write_json(
            output / "invocations" / (str(time.time_ns()) + ".json"),
            {
                "implementation_sha256": code_hash,
                "environment_implementation_sha256": environment_code_hash,
                "workers": workers,
                "retry_environments": retry_environments,
                "package_proxy": proxy,
                "native_python_images_sha256": sha256(
                    (output / "native-python-images.json").read_bytes()
                )
                if (output / "native-python-images.json").exists()
                else None,
                "pid": os.getpid(),
                "dependency_seconds": dependency_seconds,
                "slow_workers": slow_workers,
                "attempt_limits": attempt_limits,
            },
        )
        code_copy = output / "implementation" / code_hash
        code_copy.mkdir(parents=True, exist_ok=True)
        for file in Path(__file__).parent.glob("*.py"):
            target = code_copy / file.name
            if target.exists() and target.read_bytes() != file.read_bytes():
                raise ValueError("Implementation snapshot changed")
            shutil.copyfile(file, target)

        stop_workers = threading.Event()

        def worker(lane: str) -> None:
            while True:
                if stop_workers.is_set() or (output / "stop-after-active-jobs").exists():
                    return
                if not wait_for_capacity(output, minimum_free_gib, stop_workers):
                    return
                if not runtime.healthy():
                    stop_workers.wait(timeout=10)
                    continue
                network_available = network.healthy()
                held = held_runtime_tasks(output) if rolling_dependencies else set()
                job = queue.claim(held, lane=lane, preferred_task_ids=preferred_tasks)
                if job is None:
                    report = queue.report()
                    if (
                        report["pending"]
                        or report["running"]
                        or (rolling_dependencies and not report["complete_execution"])
                    ):
                        time.sleep(10)
                        continue
                    return
                root = output / "attempts" / job["task_id"] / str(job["attempts"])
                write_json(
                    root / "environment-inputs.json",
                    {
                        "sha256": environment_inputs_hash(
                            output, job["task_id"], environment_code_hash
                        )
                    },
                )
                try:
                    state, path, detail = process_job(
                        candidates[job["task_id"]],
                        job,
                        source=source,
                        output=output,
                        template=template,
                        proxy=proxy,
                        debian=debian,
                        max_attempts=attempt_limits[job["task_id"]],
                        code_hash=code_hash,
                        dependency_seconds=dependency_seconds,
                        network_available=network_available,
                        environment_code_hash=environment_code_hash,
                    )
                except DependencyDeferred as error:
                    path = root / "dependency-deferred.json"
                    write_json(path, {"reason": error.reason, "cache_preserved": True})
                    queue.defer(job["task_id"], error.reason, path)
                    print(
                        json.dumps(
                            {"task_id": job["task_id"], "state": "deferred", "reason": error.reason}
                        ),
                        flush=True,
                    )
                    continue
                except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
                    state = environment_failure_state(
                        error, job["attempts"], attempt_limits[job["task_id"]]
                    )
                    path = None
                    detail = str(error)
                    write_json(
                        output
                        / "attempts"
                        / job["task_id"]
                        / str(job["attempts"])
                        / "environment-error.json",
                        {"error": detail, "state": state},
                    )
                except ValueError as error:
                    state, path, detail = "environment_blocked", None, str(error)
                    write_json(
                        output
                        / "attempts"
                        / job["task_id"]
                        / str(job["attempts"])
                        / "environment-error.json",
                        {"error": detail, "state": state},
                    )
                except Exception as error:
                    state, path, detail = "internal_error", None, f"{type(error).__name__}: {error}"
                    write_json(
                        output
                        / "attempts"
                        / job["task_id"]
                        / str(job["attempts"])
                        / "internal-error.json",
                        {"error": detail},
                    )
                if state == "pending":
                    evidence = [detail]
                    if detail == INFRASTRUCTURE_RETRY_DETAIL:
                        evidence += [
                            p.read_text(errors="replace")
                            for pattern in ("build.log", "run.log")
                            for p in root.rglob(pattern)
                        ]
                    if any(docker_infrastructure_failure(RuntimeError(text)) for text in evidence):
                        runtime.invalidate("Docker infrastructure failure; see preserved task logs")
                queue.finish(job["task_id"], state, path, detail)
                print(
                    json.dumps(
                        {
                            "task_id": job["task_id"],
                            "attempt": job["attempts"],
                            "state": state,
                            "detail": detail[-500:],
                        }
                    ),
                    flush=True,
                )

        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            ThreadPoolExecutor(max_workers=1) as housekeeping,
        ):
            futures = [
                pool.submit(
                    worker, "slow" if index < slow_workers else "normal" if slow_workers else "all"
                )
                for index in range(workers)
            ]
            last_maintenance = time.monotonic()
            maintenance = None
            try:
                while any(not f.done() for f in futures):
                    failures = [
                        {"worker": index, "error": str(future.exception())}
                        for index, future in enumerate(futures)
                        if future.done() and future.exception() is not None
                    ]
                    if failures:
                        write_json(output / "worker-errors.json", {"failures": failures})
                        stop_workers.set()
                    report = queue.report()
                    report["workers"] = workers
                    report["updated"] = time.time()
                    report["slow_workers"] = slow_workers
                    report["dependency_seconds"] = dependency_seconds
                    report["baseline_priority_tasks"] = len(preferred_tasks)
                    report["active_worker_loops"] = sum(not future.done() for future in futures)
                    report["failed_worker_loops"] = len(failures)
                    available_gib = shutil.disk_usage(output).free / 1024**3
                    report["available_gib"] = round(available_gib, 2)
                    report["waiting_for_disk_capacity"] = available_gib < minimum_free_gib
                    report["miner_paused"] = (output / "stop-after-active-jobs").exists()
                    report["dependency_mode"] = (
                        "per_task" if rolling_dependencies else "audited_batch"
                    )
                    if rolling_dependencies:
                        report["held_runtime_tasks"] = len(held_runtime_tasks(output))
                        retry_changed_environments(
                            queue, output, environment_code_hash, legacy_hashes=tuple(legacy_hashes)
                        )
                    write_json(output / "status.json", report)
                    write_json(output / "package-network.json", network.report())
                    write_json(output / "docker-runtime.json", runtime.report())
                    if maintenance is not None and maintenance.done():
                        if maintenance.exception() is not None:
                            write_json(
                                output / "cache-maintenance-error.json",
                                {"error": str(maintenance.exception())},
                            )
                        maintenance = None
                    if maintenance is None and time.monotonic() - last_maintenance > 300:
                        maintenance = housekeeping.submit(maintain_builder_cache, output)
                        last_maintenance = time.monotonic()
                    time.sleep(10)
            except BaseException as error:
                write_json(
                    output / "controller-error.json",
                    {"type": type(error).__name__, "error": str(error)},
                )
                raise
            finally:
                stop_workers.set()
            for future in futures:
                future.result()
        report = queue.report()
        write_json(output / "status.json", report)
        write_json(output / "outcomes.json", queue.rows())
        return report
