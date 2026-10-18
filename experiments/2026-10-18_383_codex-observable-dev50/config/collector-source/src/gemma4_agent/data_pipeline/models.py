import hashlib
import json
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

Pool = Literal["external_dev", "external_selection", "external_blind"]


def sha256(value: bytes | str) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as file:
            file.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Repository(StrictModel):
    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    family: str
    pool: Pool
    domain: str
    install: list[str] = Field(default_factory=list)
    install_paths: list[str] = Field(
        default_factory=lambda: ["."], exclude_if=lambda value: value == ["."]
    )
    pytest_args: list[str] = Field(default_factory=lambda: ["tests"])
    base_pytest_args: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    environment: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    prepare_commands: list[list[str]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    system_packages: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    services: list[Literal["redis", "postgresql"]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )


class PipelineConfig(StrictModel):
    version: Literal["github_tasks_v1"] = "github_tasks_v1"
    repositories: list[Repository]
    blocked_owners: list[str]
    allowed_licenses: list[str] = ["MIT", "BSD-3-Clause", "BSD-2-Clause", "Apache-2.0"]
    python_image: str = "python:3.12-slim-bookworm"
    auxiliary_python_image: str | None = Field(default=None, exclude_if=lambda value: value is None)
    runtime_user: str | None = Field(
        default=None, pattern=r"^[a-z_][a-z0-9_-]{0,31}$", exclude_if=lambda value: value is None
    )
    platform: Literal["linux/amd64"] = "linux/amd64"
    repeats: int = Field(default=2, ge=2)
    max_files: int = Field(default=12, ge=2)
    max_changed_lines: int = Field(default=600, ge=1)
    min_problem_chars: int = Field(default=120, ge=40)
    timeout_seconds: int = Field(default=600, ge=10)
    memory_gib: int = Field(default=2, ge=2, le=16, exclude_if=lambda value: value == 2)
    temporary_megabytes: int = Field(
        default=256, ge=256, le=8192, exclude_if=lambda value: value == 256
    )
    workspace_megabytes: int = Field(
        default=768, ge=768, le=8192, exclude_if=lambda value: value == 768
    )
    fuzzy_threshold: float = Field(default=0.85, gt=0, le=1)

    @model_validator(mode="after")
    def disjoint_families(self) -> "PipelineConfig":
        pools: dict[str, Pool] = {}
        owners: dict[str, Pool] = {}
        names: set[str] = set()
        for repository in self.repositories:
            name = repository.repo.lower()
            owner = name.split("/")[0]
            if name in names or owner in {v.lower() for v in self.blocked_owners}:
                raise ValueError(f"Duplicate or blocked repository: {name}")
            names.add(name)
            for key, mapping in ((repository.family, pools), (owner, owners)):
                if key in mapping and mapping[key] != repository.pool:
                    raise ValueError(f"Family/owner overlaps pools: {key}")
                mapping[key] = repository.pool
        return self


class Candidate(StrictModel):
    task_id: str
    repo: str
    family: str
    pool: Pool
    domain: str
    pr_number: int
    pr_url: str
    issue_numbers: list[int]
    issue_urls: list[str]
    base_commit: str
    fix_commit: str
    first_fix_at: str
    created_at: str
    problem_statement: str
    problem_sha256: str
    license_spdx: str
    patch_sha256: str
    test_patch_sha256: str
    production_paths: list[str]
    test_paths: list[str]
    snapshot_sha256: str = ""
    license_at_base_sha256: str = ""
    provenance: dict[str, Any] = Field(default_factory=dict)


class StageResult(StrictModel):
    stage: str
    repeat: int
    exit_code: int
    tests: dict[str, Literal["pass", "fail", "error", "skip"]]
    log_sha256: str
    junit_sha256: str
    elapsed_seconds: float


class Verification(StrictModel):
    task_id: str
    status: Literal["accepted", "quarantine"]
    reasons: list[str]
    image_id: str
    base_image_digest: str
    platform: str
    install_lock_sha256: str
    config_sha256: str
    candidate_sha256: str
    implementation_sha256: str
    required_f2p: list[str] = Field(default_factory=list)
    required_p2p: list[str] = Field(default_factory=list)
    stages: list[StageResult] = Field(default_factory=list)
    parser_version: str = "junit_strict_v1"
    compatibility: str = "unverified"


def load_config(path: Path) -> PipelineConfig:
    return PipelineConfig.model_validate_json(path.read_text())
