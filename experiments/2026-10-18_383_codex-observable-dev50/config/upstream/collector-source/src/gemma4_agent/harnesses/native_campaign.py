import asyncio
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import httpx

from gemma4_agent.evaluation.runner import LOCAL_DISTRIBUTED_ENV, preflight, timestamp
from gemma4_agent.harnesses.native_agentless_context import AGENTLESS_CONTEXT_POLICY
from gemma4_agent.harnesses.native_agentless_structure import AGENTLESS_STRUCTURE_POLICY
from gemma4_agent.harnesses.native_context import CONTEXT_POLICY
from gemma4_agent.harnesses.native_opencode import OPENCODE_WINDOW_POLICY
from gemma4_agent.harnesses.native_provider_budget import (
    PROVIDER_BUDGET_POLICY,
    PROVIDER_WINDOW_POLICY,
    verify_provider_budget_audit,
)
from gemma4_agent.harnesses.native_qwen_context import (
    QWEN_CONTEXT_POLICY,
    QWEN_GOAL_POLICY,
    verify_qwen_context_patch,
)
from gemma4_agent.harnesses.native_repograph import validate_repograph_runtime
from gemma4_agent.harnesses.native_repograph_context import REPOGRAPH_CONTEXT_POLICY
from gemma4_agent.harnesses.native_sandbox import native_phase_one
from gemma4_agent.harnesses.native_swe_environment import (
    SWE_ENVIRONMENT_POLICY,
    verify_swe_environment,
)
from gemma4_agent.harnesses.native_transport import NativeTransportError
from gemma4_agent.harnesses.rex_compatibility import patch_rex_heredocs
from scripts import ROOT
from scripts.runtime.diagnostics import create_diagnostic
from scripts.runtime.request_audit import RequestAudit
from scripts.runtime.research_state import (
    classify_result,
    frozen_dev_ids,
    next_attempt,
    observations,
    verify_snapshot,
    write_json,
)
from scripts.runtime.research_state import tree_digest as strict_tree_digest
from scripts.runtime.research_state import tree_hashes as strict_tree_hashes
from scripts.runtime.runtime_tools import (
    HEALTH_IMAGE,
    MODEL,
    WHEEL_PROFILES,
    configure_wheel_cache,
    pinned_httpbin_wheel,
    sha256,
    verified_task_wheels,
)
from scripts.runtime.sandbox_storage import enable_data_storage
from scripts.runtime.serving_overlay import apply_serving_overlay, verified_serving_overlay
from scripts.validation.summarize_eval import EvaluationRow, summarize

NATIVE_METHODS = {
    "mini-swe-agent": {
        "source": "mini-swe-agent",
        "url": "https://github.com/SWE-agent/mini-swe-agent",
        "config": "src/minisweagent/config/benchmarks/swebench.yaml",
        "mechanism": "Unmodified upstream DefaultAgent, LitellmModel, bash tool, parser and history",
    },
    "live-swe-agent": {
        "source": "live-swe-agent",
        "url": "https://github.com/OpenAutoCoder/live-swe-agent",
        "config": "config/livesweagent_swebench.yaml",
        "backend": "mini-swe-agent-v1",
        "mechanism": "Complete original live-SWE configuration on native mini v1.17.2, including tool creation and observation reminders",
    },
    "swe-agent": {
        "source": "swe-agent",
        "url": "https://github.com/SWE-agent/SWE-agent",
        "config": "config/default.yaml",
        "mechanism": "Unmodified upstream DefaultAgent, SWEEnv, SWE-ReX, editor, file map, registry and review-on-submit",
    },
    "agentless": {
        "source": "agentless",
        "url": "https://github.com/OpenAutoCoder/Agentless",
        "config": "README_swebench.md",
        "mechanism": "Original localization/repair/test-generation/selection/rerank scripts; complete 40-patch and 40-reproducer recipe with declared BM25 and local execution substitutions",
    },
    "qwen-code": {
        "source": "qwen-code",
        "url": "https://github.com/QwenLM/qwen-code",
        "config": "package.json",
        "mechanism": "Complete original headless CLI, system prompts, native tools, subagents, history and compaction in the authors' standalone Linux package",
    },
    "openhands": {
        "source": "openhands-benchmarks",
        "url": "https://github.com/OpenHands/benchmarks",
        "config": "benchmarks/swebench/prompts/default.j2",
        "mechanism": "Complete original SWE-bench main(), SDK agent, native tools, public skills, critic, retries, fake-user continuation, condenser and patch aggregation",
    },
    "opencode": {
        "source": "opencode",
        "url": "https://github.com/anomalyco/opencode",
        "config": "packages/opencode/src/session/prompt/default.txt",
        "mechanism": "Complete authors' release CLI, native build agent, prompts, tools, child agents, history, compaction and session export",
    },
    "repograph-agentless": {
        "source": "repograph",
        "url": "https://github.com/ozyyshr/RepoGraph",
        "config": "run_repograph_agentless.sh",
        "mechanism": "Complete authors' original graph construction and three-stage Agentless localization, ten-patch repair, normalization and majority voting recipe",
    },
}

REPAIRED_POLICIES = {
    "agentless-structure-v2": {
        "parent_exp": "2026-10-08_015_agentless-agentless-context-v1-native",
        "hypothesis": "Recover missing async code evidence and unusable localization samples in complete Agentless; measure whether the declared structural repair improves dev solves and cost",
        "single_change": "Bundled async AST augmentation, unique-symbol location recovery, validated coarse fallback, 2048-token localization replies and bounded numbered declaration views; retain the original 40-patch/40-reproducer prompts, stages and reranking",
    },
    "qwen-goal-v2": {
        "parent_exp": "2026-10-08_017_qwen-code-qwen-context-v1-native",
        "hypothesis": "Replace premature one-shot completion with Qwen's native autonomous Goal execution and reduce oversized native tool evidence; measure quality and cost on dev75",
        "single_change": "Bundled native /goal objective with explicit implementation intent, unlimited Goal spend/turn/time settings, smaller supported tool previews/batch budget and one recent file restored by native compaction; inherit the audited qwen-context-v1 provider bridge",
    },
    "opencode-window-v2": {
        "parent_exp": "2026-10-08_016_opencode-provider-budget-v1-native",
        "hypothesis": "Prevent oversized read batches and clarify implementation intent in original OpenCode; measure the declared bounded-provider system on dev75",
        "single_change": "Bundled explicit task intent, supported smaller native tool previews and exact API-history fitting that preserves the complete issue and tool-call groups; inherit the original CLI, tools, prompts, child agents and sampling",
    },
}


def tree_digest(directory: Path) -> str:
    return strict_tree_digest(directory, allow_internal_symlinks=True)


def tree_hashes(directory: Path) -> dict[str, str]:
    return strict_tree_hashes(directory, allow_internal_symlinks=True)


def freeze_source(source: Path, target: Path) -> str:
    """Copy the complete tracked upstream checkout, preserving executable tools."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=source, text=True).strip():
        raise ValueError("Native upstream checkout must be clean")
    files = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=source).split(b"\0")
    target.mkdir()
    for raw in files:
        if not raw:
            continue
        metadata, name = raw.split(b"\t", 1)
        mode, object_id, stage = metadata.split()
        if stage != b"0":
            raise ValueError("Native upstream checkout has an unresolved index entry")
        relative = Path(os.fsdecode(name))
        path = source / relative
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if mode == b"160000":
            actual = freeze_source(path, destination)
            if actual != object_id.decode():
                raise ValueError(f"Native submodule differs from its Git link: {relative}")
        elif path.is_symlink():
            if not path.resolve().is_relative_to(source.resolve()):
                raise ValueError(f"Native upstream symlink escapes the source checkout: {relative}")
            destination.symlink_to(os.readlink(path))
        else:
            shutil.copy2(path, destination)
    return commit


def populate_native(
    run: Path,
    method: str,
    *,
    diagnostic: bool,
    evidence: Path | None = None,
    probe_ids: list[str] | None = None,
    policy: str | None = None,
) -> None:
    supported_policies = {
        "context-v1": {"mini-swe-agent", "live-swe-agent"},
        "heredoc-v1": {"swe-agent"},
        "swe-context-v1": {"swe-agent"},
        "swe-environment-v1": {"swe-agent"},
        "agentless-context-v1": {"agentless"},
        "agentless-structure-v2": {"agentless"},
        "provider-budget-v1": {"qwen-code", "opencode"},
        "qwen-context-v1": {"qwen-code"},
        "qwen-goal-v2": {"qwen-code"},
        "opencode-window-v2": {"opencode"},
        "repograph-context-v1": {"repograph-agentless"},
    }
    if policy is not None and method not in supported_policies.get(policy, set()):
        raise ValueError(f"Unsupported native method/policy combination: {method}/{policy}")
    binding, gpu = preflight()
    spec = NATIVE_METHODS[method]
    default_probes = (
        ["fastapi_11194", "httpx_3672", "requests_6589", "rich_2725"]
        if method in {"agentless", "repograph-agentless"}
        or (method == "qwen-code" and policy in {"qwen-context-v1", "qwen-goal-v2"})
        else ["httpx_3672"]
    )
    if policy == "swe-environment-v1":
        default_probes = ["fastapi_11194", "httpx_3672", "requests_6629", "rich_2725"]
    ids = (probe_ids or default_probes) if diagnostic else frozen_dev_ids(ROOT)
    if not set(ids).issubset(frozen_dev_ids(ROOT)) or len(ids) != len(set(ids)):
        raise ValueError("Native diagnostics require unique development task IDs")
    for name in ("config", "splits", "logs", "artifacts"):
        (run / name).mkdir()
    commit = freeze_source(ROOT / "data/harness_sources" / spec["source"], run / "config/upstream")
    backend = None
    if "backend" in spec:
        backend = freeze_source(
            ROOT / "data/harness_sources" / spec["backend"], run / "config/backend"
        )
    shutil.copyfile(ROOT / binding["health_manifest"], run / "config/health_manifest.json")
    shutil.copyfile(ROOT / "experiments/_splits/cv_v1/manifest.json", run / "splits/manifest.json")
    (run / "splits/eval_ids.txt").write_text("\n".join(ids) + "\n")
    connector = {
        "upstream_config": spec["config"],
        "model_name": "openai/" + str(MODEL),
        "worker_python": str(ROOT / ".venv-native/bin/python"),
        "max_model_len": 32768,
        "batch_phase_one_limit_s": 43200,
        "per_task_time_limit_s": None,
        "adk_solver": False,
        "changes": [
            "Gemma model and local OpenAI-compatible endpoint replace the example model/provider",
            "Native Docker execution attaches to the official prepared task container instead of creating a SWE-bench image",
            "/testbed is a symlink to /workspace; upstream prompt text is unchanged",
            "Missing local Gemma dollar prices ignored using the upstream supported cost_tracking option",
            "Only the issue problem_statement reaches the solver, matching native SWE-bench task input",
            "32k server context and 12-hour batch phase-one cap; original native step/command limits retained",
        ],
        "sampling": "Native configuration; omitted fields inherit the pinned Gemma server defaults",
        "submission_policy": "Only upstream submission output; no custom diff fallback or hidden-test reranking",
    }
    if method == "live-swe-agent":
        connector["backend_commit"] = backend
        connector["changes"].append(
            "mini v1.17.2 is pinned for the original live-SWE v1 configuration ABI; the authors do not pin a backend version"
        )
    if method == "swe-agent":
        connector["changes"] = [
            "Gemma and its local OpenAI endpoint replace the provider/model; original temperature=0 and top_p=1 are retained",
            "Original SWE-ReX server/client use a Unix-socket connector to the official prepared network-disabled task container",
            "Original registry, editor/file map and review-on-submit tool bundles are installed unchanged",
            "Native supported preexisting repository configuration points to /workspace; original prompts are unchanged",
            "Native missing-price dollar caps are disabled through supported cost-limit configuration fields",
            "Native custom-tokenizer factory loads the frozen local Gemma tokenizer instead of fetching it from Hugging Face",
            "Tool install commands use transferred pinned tree-sitter wheels with PIP_NO_INDEX; task Python packages are isolated from the ReX server dependencies",
            "RemoteDeployment.is_alive forwards the timeout argument required by SWE-agent to the original runtime",
            "The ReX server runs from its isolated dependency directory to prevent task modules shadowing server packages",
            "Only issue problem_statement reaches the solver; official hidden tests remain evaluator-only",
            "32k context and 12-hour batch phase-one cap; original command/execution/requery policies retained",
        ]
        for name in ("rex-site", "tool-wheels"):
            shutil.copytree(
                ROOT / "third_party/native-runtime" / name, run / "config/assets" / name
            )
        connector["assets_sha256"] = tree_digest(run / "config/assets")
        shutil.copyfile(MODEL / "tokenizer.json", run / "config/model-tokenizer.json")
        connector["tokenizer_sha256"] = sha256(run / "config/model-tokenizer.json")
    if method == "agentless":
        connector["changes"] = [
            "Gemma and its local OpenAI endpoint replace the model/provider; original stage prompts and sampling are retained",
            "Native argparse defaults/README commands are used; the parsed model field is replaced with the local Gemma model ID",
            "A sanitized local row/column dataset adapter replaces SWE-bench downloads; original AST structure is built from the prepared base repository",
            "OpenAI text-embedding-3-small retrieval is replaced by deterministic BM25 over the same filtered Python files; original file-combination policy is retained",
            "Local Gemma token counting and 32768 replace GPT token counting and the original 128000 context constant",
            "Visible base regression tests and generated reproducers execute in isolated copies of the prepared SDK task container instead of SWE-bench-specific images",
            "Visible pytest JUnit results supply regression statuses; unchanged upstream stdout criteria supply reproduction statuses",
            "Original 4 location samples, 40 repair samples, 40 reproduction samples, normalization and final voting are retained",
            "The flake8 dependency called by the original patch checks is pinned; its native console entry point is installed with the Linux worker interpreter",
            "Only the issue and base repository metadata reach the solver; official hidden tests never enter candidate selection",
            "Tasks execute complete recipes sequentially rather than batching stages over the dataset; upstream cross-task test worker concurrency is not reproduced",
            "32k context and 12-hour batch phase-one cap; original 1200-second regression and 600-second reproduction timeouts retained",
        ]
        shutil.copyfile(MODEL / "tokenizer.json", run / "config/model-tokenizer.json")
        connector["tokenizer_sha256"] = sha256(run / "config/model-tokenizer.json")
        shutil.copytree(
            ROOT / "third_party/native-visible-extras/site", run / "config/assets/visible-extras"
        )
        connector["visible_extras_sha256"] = tree_digest(run / "config/assets/visible-extras")
        shutil.copytree(
            ROOT / "runtime/native/visible-tests", run / "config/runtime/native/visible-tests"
        )
        connector["changes"].extend(
            [
                "Only visible-test subprocesses receive isolated optional dependencies pinned in runtime/native/visible-tests/uv.lock; the task interpreter, core dependencies and official verifier remain unchanged",
                "Visible baseline must complete collection and contain passing test cases; empty or broken regression execution is a compatibility failure",
                "Native file localization and regression selection reserve their original completion allowance plus chat framing inside the 32768-token context ceiling",
                "Original regression-selection main() is invoked directly so runpy does not reset the adapted module context constant",
            ]
        )
    if method == "qwen-code":
        payload = ROOT / "third_party/qwen-runtime"
        archive = payload / "standalone/qwen-code-linux-x64.tar.gz"
        expected = (archive.parent / "SHA256SUMS").read_text().split()[0]
        if sha256(archive) != expected:
            raise ValueError("Qwen Code standalone archive checksum differs")
        downloads = json.loads((payload / "download-manifest.json").read_text())
        if downloads["qwen_source_commit"] != commit:
            raise ValueError("Qwen Code standalone build source differs from the frozen checkout")
        assets = run / "config/assets/qwen-code"
        assets.mkdir(parents=True)
        for source in (
            archive,
            archive.parent / "SHA256SUMS",
            payload / "download-manifest.json",
            payload / "linux-modules/manifest.json",
        ):
            target = (
                "linux-modules-manifest.json" if source.name == "manifest.json" else source.name
            )
            shutil.copyfile(source, assets / target)
        connector["assets_sha256"] = tree_digest(assets)
        connector["changes"] = [
            "The original CLI is built with the pinned project pnpm version and the authors' build, bundle, prepare-package and standalone-package scripts; Linux Node and native modules are transferred from verified upstream archives",
            "Gemma replaces the provider/model through the original OpenAI adapter; one local model provider handles main, compaction and inherited side-model requests",
            "Native generationConfig.contextWindowSize=32768 selects the original token clamping and compaction policy; no custom sampling, thinking or output limits are added",
            "The complete CLI runs inside the official prepared task container; a byte-preserving TCP/Unix relay exposes only the audited local model endpoint without external networking",
            "Fresh QWEN_HOME settings avoid cross-task memory and operator configuration; original repository context loading, tools, prompts and built-in skills remain",
            "Original headless --approval-mode yolo permits native actions in the isolated task container; no additional task, turn or tool-call cap is added",
            "Only the sanitized issue is passed as --prompt; original CLI stream-json messages and terminal envelope are retained",
            "After native successful completion, a disposable Git index exports tracked, committed and untracked nonignored edits against the prepared base; native errors produce no patch fallback",
            "The original standalone packager has no Linux audio-capture prebuild in this source; headless coding does not use streaming voice",
            "32k server context and a 12-hour phase-one batch cap apply; original tool, retry and generation policies remain",
        ]
        connector["submission_policy"] = (
            "Prepared-base workspace diff only after original CLI successful completion; no error salvage or custom candidate reranking"
        )
    if method == "opencode":
        payload = ROOT / "third_party/opencode-runtime"
        manifest = json.loads((payload / "manifest.json").read_text())
        archive = payload / "opencode-linux-x64.tar.gz"
        if manifest["source_commit"] != commit or sha256(archive) != manifest["asset_sha256"]:
            raise ValueError("OpenCode release differs from its frozen source or archive digest")
        dependencies = json.loads((payload / "dependency-manifest.json").read_text())
        ripgrep = next(item for item in dependencies if item["package"] == "ripgrep")
        if ripgrep["version"] != "15.1.0" or sha256(payload / "rg") != ripgrep["binary_sha256"]:
            raise ValueError("OpenCode offline ripgrep differs from its upstream pin")
        assets = run / "config/assets/opencode"
        assets.mkdir(parents=True)
        for name in (
            "opencode-linux-x64.tar.gz",
            "manifest.json",
            "dependency-manifest.json",
            "rg",
        ):
            shutil.copy2(payload / name, assets / name)
        connector["assets_sha256"] = tree_digest(assets)
        connector["changes"] = [
            "The complete original Linux x64 release binary is pinned by its GitHub release digest and the release tag's source commit",
            "A supported local OpenAI-compatible provider uses Gemma for main, small and inherited child-agent requests; sampling and thinking overrides are omitted",
            "Model context metadata is 32768; output metadata is 16384, matching the NVIDIA Gemma 4 31B entry in the pinned authors' model-catalog fixture; native clamping and compaction remain",
            "The original CLI runs in the official prepared task container with a byte-preserving model-only Unix/TCP relay and no external networking",
            "Fresh native home and XDG directories isolate task state; original repository instructions, tools, agents, built-in plugins and context processing remain",
            "The original --auto option approves native permission requests inside the isolated container; no task, turn or tool-call limit is added",
            "The authors' ripgrep 15.1.0 binary is preloaded in its original cache location; update, catalog refresh, sharing and LSP downloads are disabled for offline execution",
            "Only the sanitized issue enters the run command; original JSON events, native main-session export and task-tool child-session exports are retained",
            "Successful original CLI completion and a completed native session precede prepared-base diff export through a disposable Git index; no failed-run patch fallback is added",
            "32k server context and a 12-hour phase-one batch cap apply; original native tools, retries and compaction policies remain",
        ]
        connector["submission_policy"] = (
            "Prepared-base workspace diff after original CLI and native session completion; no error salvage or custom reranking"
        )
    if method == "repograph-agentless":
        for name in ("repograph-runtime", "repograph-agentless-runtime"):
            payload = ROOT / "third_party" / name
            validate_repograph_runtime(payload, commit)
            copied = run / "config/assets" / name
            shutil.copytree(payload, copied, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            connector[name + "_sha256"] = tree_digest(copied)
        shutil.copytree(
            ROOT / "runtime/native/repograph",
            run / "config/runtime/native/repograph",
            ignore=shutil.ignore_patterns(".venv", "__pycache__"),
        )
        shutil.copyfile(MODEL / "tokenizer.json", run / "config/model-tokenizer.json")
        connector["tokenizer_sha256"] = sha256(run / "config/model-tokenizer.json")
        connector["changes"] = [
            "Gemma replaces the original GPT provider through the same OpenAI request engine; original temperatures, 300-token localization output, 1024-token repair output and ten-sample recipe remain",
            "The original three-stage run_repograph_agentless.sh flags and native main() functions remain; repair consumes the actual default localization output instead of the script's mismatched filename",
            "A sanitized single-task dataset and prepared base AST replace SWE-bench downloads and cached benchmark structures; the leftover first-55-task resume offset is removed",
            "The pinned original CodeGraph builds definition/reference tags and its graph inside the network-disabled prepared task; the authors' scratch-graph filter excludes paths containing test unless the task ID begins pytest",
            "Declared builder/consumer interface repairs preserve root paths, async AST lookup, tag records, reference start coordinates and class method serialization; original graph algorithms and prompts remain",
            "The original graph pickle bytes and raw JSONL tags are retained; the same tags are serialized as the JSON array expected by the original consumer",
            "Isolated locked CPython 3.12 graph and Agentless dependency payloads supply native parsers, OpenAI 1.42 with HTTPX 0.27, libcst and flake8; the official task interpreter and verifier remain unchanged",
            "Gemma replaces GPT text token counting; numeric 128000 comparisons become 31232 to reserve native completion and framing. Prompt string constants remain unchanged. Each actual chat template is counted before generation with 128 framing tokens reserved within 32768; oversized input fails without issue or repair truncation",
            "The original normalization and ten-sample majority vote remain. The authors' plausible flag marks every patch true and executes no regression or reproducer tests; no later Agentless test policy is injected",
            "Only the original reranker's selected patch reaches the official verifier; hidden tests never select or repair candidates",
            "32k context and a 12-hour phase-one batch cap apply; the original API retry/alarm policy remains without extra per-task, tool or turn caps",
        ]
        connector["submission_policy"] = (
            "Original ten-sample normalization and majority vote, including its unchanged constant-true plausible flags"
        )
    if method == "openhands":
        payload = ROOT / "third_party/openhands-runtime"
        manifest = json.loads((payload / "manifest.json").read_text())
        if manifest["sources"]["benchmark"] != commit:
            raise ValueError("OpenHands benchmark bundle differs from its frozen upstream")
        sdk_source = ROOT / "data/harness_sources/openhands-benchmarks/vendor/software-agent-sdk"
        sdk_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=sdk_source, text=True
        ).strip()
        if manifest["sources"]["sdk"] != sdk_commit:
            raise ValueError("OpenHands SDK bundle differs from the author's Git submodule")
        shutil.copytree(payload, run / "config/assets/openhands")
        copied = run / "config/assets/openhands"
        for name, digest in manifest["bundles"].items():
            if sha256(copied / name) != digest:
                raise ValueError(f"OpenHands bundle differs from its manifest: {name}")
        if tree_digest(copied / "site") != manifest["site_sha256"]:
            raise ValueError("OpenHands runtime dependencies differ from their manifest")
        shutil.copytree(ROOT / "runtime/native/openhands", run / "config/runtime/native/openhands")
        shutil.copyfile(MODEL / "tokenizer.json", run / "config/model-tokenizer.json")
        connector.update(
            worker_python=str(ROOT / ".runtime/native-openhands/bin/python"),
            openhands_sources=manifest["sources"],
            assets_sha256=tree_digest(copied),
            tokenizer_sha256=sha256(run / "config/model-tokenizer.json"),
            submission_policy="Original main() aggregate choice, including its native error-patch recovery; no additional salvage or hidden-test selection",
        )
        connector["changes"] = [
            "Gemma and its local OpenAI endpoint replace the provider/model; upstream LLM defaults remain with a 32768 input ceiling",
            "The complete authors' SWE-bench main() runs with the exact Git-pinned SDK 1.27.0 submodule and runtime dependency versions",
            "A sanitized issue/repository adapter replaces dataset downloads; the prepared SDK synthetic baseline SHA replaces historical base_commit inside the original repository setup",
            "Fresh network-disabled clones of the official prepared task replace authors' Docker image builds; original agent-server API, HTTP/SSE/WebSocket clients and tools remain",
            "Only frozen native runtime packages, original public skills, local tokenizer and private transport sockets are mounted; the native site is read-only and task test Python dependencies are retained",
            "Prepared bind-mounted site-packages are snapshotted into the private image and restored per native attempt; PYTHONPATH and generated editable-install metadata point to the active repository copy",
            "Original benchmark environment setup commands run against each fresh native workspace",
            "Local tokenizer JSON supplies the original LiteLLM token counter without fetching tokenizer data from the Hub; no Transformers chat-template counting claim",
            "Immutable Git bundles supply original version lookup and public skill loading offline; EXTENSIONS_REF pins the declared public extension revision with the original selection behavior",
            "Other benchmark-domain and development packages excluded by the declared runtime export are not used by the selected original SWE-bench inference entry point",
            "The default upstream instruction mentions a Conda environment absent from the official prepared task; the original prompt is retained",
            "Only issue problem_statement, repo and prepared baseline metadata enter the solver; official hidden tests remain evaluator-only",
            "32k server context and 12-hour batch phase-one cap; original iterations, critic/retry, fake-user and timeout policies are retained without added per-task caps",
            "One original benchmark worker operates on each task recipe; cross-task original benchmark concurrency is not reproduced",
        ]
    if policy in {"context-v1", "swe-context-v1", "swe-environment-v1"}:
        connector["context_policy"] = CONTEXT_POLICY
        connector["changes"].append(
            "Declared context-v1 improvement: exact server chat-template token counting, bounded API observations, and oldest complete action-group eviction; full native traces retained"
        )
        connector["changes"].append(
            "Explicit 8192 output tokens and 4096 thinking tokens reserve space within 32768; original temperature/top_p and parser are retained"
        )
        connector["sampling"] = CONTEXT_POLICY["sampling_policy"]
    if policy in {"swe-context-v1", "swe-environment-v1"}:
        connector["gemma_reasoning_bridge"] = True
        connector["changes"].append(
            "Gemma's reasoning_content populates the original SWE-agent thought field; outgoing API history restores the original final content and a reasoning alias accepted by the pinned vLLM parser. Raw provider responses are retained before adaptation. This declared provider-memory change is bundled with context management, not a component gain."
        )
    if policy == "swe-environment-v1":
        if commit != SWE_ENVIRONMENT_POLICY["source_commit"]:
            raise ValueError("SWE-agent environment adaptation requires its pinned source")
        connector["swe_environment_policy"] = SWE_ENVIRONMENT_POLICY
        connector["changes"].append(
            "Declared swe-environment-v1 adapter: private PATH wrappers invoke the initial prepared task python/python3, adding original native tool libraries first and prepared dependency paths after the current PYTHONPATH. Persistent shell state, tool source, prompts and verifier environment remain; wrapper hashes and observed registry loading are retained"
        )
    if policy == "repograph-context-v1":
        connector["policy"] = policy
        connector["repograph_context_policy"] = REPOGRAPH_CONTEXT_POLICY
        connector["changes"].append(
            "Declared repograph-context-v1 adaptation: oversized disposable localization skeletons shorten long literals, then annotations/defaults if necessary, to 7000 Gemma text tokens per file. Original prompt strings, identifiers, graph, output allowances, ten-sample sampling and vote remain. The complete provider request still must fit 32768 without truncating the issue or editable repair context"
        )
    if policy in {"agentless-context-v1", "agentless-structure-v2"}:
        connector["policy"] = policy
        connector["agentless_context_policy"] = (
            AGENTLESS_STRUCTURE_POLICY
            if policy == "agentless-structure-v2"
            else AGENTLESS_CONTEXT_POLICY
        )
        connector["changes"].extend(
            [
                "Declared Agentless output repair: original 40-patch/40-reproducer recipe, prompts, temperature and reranker remain; repair output grows from 1024 to 4096 tokens and reproducer output from 1024 to 2048",
                "Exact server tokenization includes the native system/user messages and reserves each actual stage output plus 128 framing tokens inside 32768; the issue and editable repair context are never silently truncated",
                "Oversized localization skeletons compact long literal payloads, then annotations/default values if necessary; class, method, function, argument and assigned variable identifiers remain",
                "Oversized fine-localization code views shorten long string literals while preserving original source line numbers; executable repository files and repair SEARCH context remain unchanged",
                "No additional thinking, tool, turn or per-task limit is introduced; native stage sampling and all recorded raw provider responses remain",
            ]
        )
    if policy == "agentless-structure-v2":
        connector["changes"].append(REPAIRED_POLICIES[policy]["single_change"])
    if policy in {"provider-budget-v1", "qwen-context-v1", "qwen-goal-v2", "opencode-window-v2"}:
        connector["policy"] = policy
        connector["provider_budget_policy"] = PROVIDER_BUDGET_POLICY
        connector["changes"].extend(
            [
                "The provider-budget-v1 bridge counts the exact native chat template through the serving tokenizer before every model request; it decreases only requested completion allowance to remaining context with 128 framing tokens reserved",
                "Original tools, sampling and reasoning remain; exact provider validation never truncates the issue",
                "A separate provider bridge preserves original request payloads and hashes beside output-change events and unchanged raw response bytes with completion/status metadata; the byte-preserving research auditor records actual forwarded model requests",
            ]
        )
    if policy in {"qwen-context-v1", "qwen-goal-v2"}:
        if commit != QWEN_CONTEXT_POLICY["source_commit"]:
            raise ValueError("Qwen context adaptation requires its pinned original source")
        connector["qwen_context_policy"] = QWEN_CONTEXT_POLICY
        connector["changes"].append(
            "Declared qwen-context-v1 adaptation: only the pinned bundle's ESTIMATE_CLAMP_OVERHEAD_PAD initializer changes from 20000 to zero because the exact provider tokenizer validates the complete request. Native output ceiling, 10000-token window-clamp margin, 4000-token room floor, compaction thresholds, recovery, prompts, tools and sampling remain; source/bundle bytes and the one substitution are hashed"
        )
    if policy == "qwen-goal-v2":
        connector["qwen_goal_policy"] = QWEN_GOAL_POLICY
        connector["changes"].append(REPAIRED_POLICIES[policy]["single_change"])
    if policy == "opencode-window-v2":
        connector["opencode_window_policy"] = OPENCODE_WINDOW_POLICY
        connector["changes"].append(REPAIRED_POLICIES[policy]["single_change"])
    if method == "swe-agent":
        connector["changes"].append(
            "A transparent completion observer records actual response token usage, including reasoning and tool arguments; original native estimates are retained separately"
        )
    if policy in {"heredoc-v1", "swe-context-v1", "swe-environment-v1"}:
        connector["policy"] = policy
        connector["heredoc_patch"] = patch_rex_heredocs(run / "config/assets/rex-site")
        connector["assets_sha256"] = tree_digest(run / "config/assets")
        connector["changes"].append(
            "Declared heredoc-v1 repair: heredoc syntax selects ReX's existing raw-command/unique-terminator fallback instead of AST splitting that discards heredoc bodies; original commands and persistent shell semantics are preserved"
        )
    write_json(run / "config/connector.json", connector, exclusive=True)
    if evidence is not None:
        proof = verify_native_probe(evidence, method)
        shutil.copyfile(evidence / "proof.json", run / "config/compatibility.json")
        if proof["upstream_sha256"] != tree_digest(run / "config/upstream"):
            raise ValueError("Upstream source differs from the native compatibility probe")
        if proof["connector"] != connector:
            raise ValueError("Native connector differs from the compatibility probe")
    source_paths = [
        *(ROOT / "src/gemma4_agent/harnesses").glob("native*.py"),
        ROOT / "src/gemma4_agent/harnesses/rex_compatibility.py",
        ROOT / "scripts/harnesses/native.py",
        ROOT / "scripts/harnesses/native_worker.py",
        ROOT / "scripts/__init__.py",
        ROOT / "scripts/harnesses/__init__.py",
        ROOT / "src/gemma4_agent/__init__.py",
        ROOT / "src/gemma4_agent/harnesses/__init__.py",
        ROOT / "src/gemma4_agent/evaluation/runner.py",
        ROOT / "scripts/validation/summarize_eval.py",
    ]
    source_paths += [
        ROOT / "scripts/runtime" / name
        for name in (
            "request_audit.py",
            "runtime_tools.py",
            "sandbox_storage.py",
            "serving_overlay.py",
            "research_state.py",
            "diagnostics.py",
        )
    ]
    for path in source_paths:
        target = run / "config/wrapper" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    for relative in (
        "runtime/native/pyproject.toml",
        "runtime/native/uv.lock",
        "runtime/native/dependencies.lock",
    ):
        target = run / "config" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    if evidence is not None:
        for relative, digest in proof["source_hashes"].items():
            if sha256(ROOT / relative) != digest:
                raise ValueError(f"Native implementation differs from the probe: {relative}")
    for name in ("download_manifest.json", "generation_config.json", "config.json"):
        shutil.copyfile(MODEL / name, run / "config" / ("model-" + name))
    versions = {}
    for package in ("swegemma", "adk-submission", "adk-eval-core", "litellm", "vllm", "pydantic"):
        versions[package] = importlib.metadata.version(package)
    plan = {
        "schema_version": "runtime_diagnostic_v1" if diagnostic else "experiment_v2",
        "exp_id": None if diagnostic else run.name,
        "run_id": run.name,
        "phase": "A",
        "run_type": "evaluation",
        "parent_exp": (
            "2026-10-07_013_swe-agent-swe-context-v1-native"
            if policy == "swe-environment-v1"
            else "2026-10-06_001_no-lora-sample"
            if policy == "repograph-context-v1"
            else "2026-10-06_001_no-lora-sample"
            if policy in {"provider-budget-v1", "qwen-context-v1"}
            else "2026-10-07_012_agentless-native"
            if policy == "agentless-context-v1"
            else "2026-10-07_011_swe-agent-heredoc-v1-native"
            if policy == "swe-context-v1"
            else "2026-10-07_007_swe-agent-native"
            if policy == "heredoc-v1"
            else "2026-10-07_003_mini-swe-agent-native"
            if policy is not None and method == "mini-swe-agent"
            else "2026-10-07_004_live-swe-agent-native"
            if policy is not None
            else "2026-10-06_001_no-lora-sample"
        ),
        "hypothesis": (
            "Keep native SWE-agent tools and prepared Python dependencies usable after a solver changes PYTHONPATH; retain the previous context/reasoning/heredoc adaptations and measure the separately registered system"
            if policy == "swe-environment-v1"
            else "Fit oversized RepoGraph localization skeletons into the Gemma 32k window while retaining original prompts, graph, ten-patch sampling and voting; measure the declared view adaptation"
            if policy == "repograph-context-v1"
            else "Prevent native Qwen estimate padding from requesting one-token replies inside a usable 32k Gemma window; measure the declared numeric context adaptation and exact provider bridge with original native prompts, tools and recipe"
            if policy == "qwen-context-v1"
            else f"Make native {method} completion reservations compatible with the actual Gemma 32k chat template; measure original agent quality and costs with an output-only provider adaptation"
            if policy == "provider-budget-v1"
            else "Reduce truncated repair completions and oversized localization failures in full native Agentless on Gemma; measure the declared bundled adaptation against the no-LoRA baseline"
            if policy == "agentless-context-v1"
            else "Preserve Gemma reasoning history and prevent context overflow in native SWE-agent while retaining the heredoc repair; measure the bundled system against the no-LoRA baseline"
            if policy == "swe-context-v1"
            else "Restore complete heredoc execution in native SWE-agent using the existing ReX raw-command fallback; measure quality and costs with unchanged prompts, sampling and limits"
            if policy == "heredoc-v1"
            else f"Prevent context overflow in native {method} using a bounded API history and explicit output/thinking reserves; measure whether the complete system exceeds the no-LoRA baseline"
            if policy is not None
            else f"Measure full native {method} on Gemma and the frozen local task environment"
        ),
        "single_change": (
            "Private task Python PATH wrappers preserve original native tool and prepared dependency import paths; inherited swe-context-v1 context/reasoning/heredoc policies remain"
            if policy == "swe-environment-v1"
            else "Compact only oversized localization skeleton views; original RepoGraph graph, prompts, output allowances, ten-sample sampling and voting remain"
            if policy == "repograph-context-v1"
            else "Bundled removal of redundant native estimate padding and exact provider chat/output validation; original output ceiling, window clamp, prompts, tools, sampling and compaction retained"
            if policy == "qwen-context-v1"
            else "Exact provider chat token counting and output-only clamping; original prompts, tools, native context policy and sampling retained"
            if policy == "provider-budget-v1"
            else "Bundled stage output allowances, exact request token counting and oversized localization views; original prompts, 40-patch/40-reproducer sampling, parser and reranking retained"
            if policy == "agentless-context-v1"
            else "Bundled heredoc repair, bounded API history, explicit thinking/output reserves and Gemma reasoning-field bridge; original prompts, tools, parser, temperature and submission retained"
            if policy == "swe-context-v1"
            else "Heredoc AST splitting uses the original raw-command fallback; no history, model sampling, prompt, tool or limit changes"
            if policy == "heredoc-v1"
            else "Bundled context/output management policy; upstream prompts, tools, parser, temperature and submission retained"
            if policy is not None
            else "Complete native system comparison; model/provider and task environment substitutions declared"
        ),
        "method": method,
        "campaign": f"native-{policy}" if policy is not None else "public-native-v1",
        "native_connector": connector,
        "upstream": {
            **spec,
            "commit": commit,
            "backend_commit": backend,
            "tree_sha256": tree_digest(run / "config/upstream"),
        },
        "candidate_sha256": tree_digest(run / "config"),
        "candidate_trees": {"config/upstream": tree_digest(run / "config/upstream")},
        "input_hashes": {"config/" + k: v for k, v in tree_hashes(run / "config").items()}
        | {"splits/" + k: v for k, v in tree_hashes(run / "splits").items()},
        "source_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in source_paths},
        "allow_internal_symlinks": True,
        "split_id": "cv_v1",
        "eval_protocol": "smoke" if diagnostic else "dev",
        "dataset_sha256": sha256(ROOT / "data/tasks.jsonl"),
        "split_manifest_sha256": sha256(run / "splits/manifest.json"),
        "task_ids_sha256": sha256(run / "splits/eval_ids.txt"),
        "health_manifest_sha256": sha256(run / "config/health_manifest.json"),
        "planned_observations": len(ids),
        "seeds": [],
        "replicates": [0],
        "observation_key": "replicate_id",
        "effective_http_seed": None,
        "model": MODEL.name,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "model_revision": json.loads((MODEL / "download_manifest.json").read_text())[
            "model_handle"
        ],
        "harness": {
            **versions,
            "docker_digest": binding["docker_digest"],
            "local_environment_binding": binding,
        },
        "hardware": {
            "gpu_devices": gpu,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "tp": 1,
        },
        "effective_config": connector,
        "search_budget": (
            {
                "variants": 2 if policy == "context-v1" else 1,
                "tasks_per_variant": 75,
                "feedback": "dev only; no selection/final access",
            }
            if policy is not None
            else None
        ),
        "selection_rule": (
            "Require all dev75 outcomes. Shortlist if all-task and healthy-task solves exceed the no-LoRA baseline (38/75 and 33/59); compare matching-task wins/losses and cost. Unseeded bundled adaptation is not a component or paired RNG gain. Selection and four-L4 replay remain separate gates."
            if policy is not None
            else "Require all dev75 observations; report native system quality and measured cost without component or paired RNG claims"
        ),
        "l4_replay_gate": "pending; native local runtime is not an ADK submission or an L4 replay",
        "solver_artifacts": [{"path": "config/upstream", "purpose": spec["mechanism"]}],
        "research_context": [
            {"path": p, "sha256": sha256(ROOT / p)}
            for p in (
                "skills/gemma4-developer-agent/validation.md",
                "skills/gemma4-developer-agent/experiments.md",
            )
        ],
        "registered_at_utc": timestamp(),
        "compatibility_evidence": str(evidence) if evidence is not None else None,
    }
    if policy in REPAIRED_POLICIES:
        plan.update(REPAIRED_POLICIES[policy])
    write_json(run / "run.json", plan, exclusive=True)
    write_json(
        run / ("status.json" if diagnostic else "metrics.json"),
        {
            "schema_version": plan["schema_version"],
            "exp_id": plan["exp_id"],
            "status": "planned",
            "incomplete": True,
            "derived": None,
            "decision": "pending",
            "phase_one_used_s": 0.0,
            "started_at_utc": None,
            "finished_at_utc": None,
        },
        exclusive=True,
    )
    (run / "experiment.md").write_text(
        f"# {run.name} — native {method}\n\n"
        f"{spec['mechanism']}. Source: [{spec['url']}]({spec['url']}), commit `{commit}`.\n\n"
        "Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes "
        "are frozen before inference. "
        + (
            REPAIRED_POLICIES[policy]["single_change"] + ". "
            if policy in REPAIRED_POLICIES
            else "The declared swe-environment-v1 adapter retains the previous context/reasoning/heredoc bundle and preserves native tool and prepared dependency imports through private Python PATH wrappers. Original tools, prompts and evaluator environment remain. "
            if policy == "swe-environment-v1"
            else "The declared repograph-context-v1 adaptation compacts oversized disposable localization skeletons only. Original graph, prompt strings, ten-sample recipe, output allowances and voting remain; complete provider requests still must fit 32k. "
            if policy == "repograph-context-v1"
            else "The declared qwen-context-v1 adaptation replaces the native estimate padding with exact provider request validation. One numeric bundle initializer changes; original window clamp, compaction, output ceiling, prompts, tools and sampling remain. Original and forwarded requests and bundle hashes are retained. "
            if policy == "qwen-context-v1"
            else "The declared provider-budget-v1 adaptation counts actual chat-template tokens and clamps only output allowance. Original prompts, tools, sampling, reasoning and native context processing remain; original and forwarded requests are audited separately. "
            if policy == "provider-budget-v1"
            else "The declared Agentless bundle increases repair/reproducer output and bounds oversized localization views with exact request token counting. Original prompts, native stages, 40-patch/40-reproducer sampling and reranking remain. "
            if policy == "agentless-context-v1"
            else "The declared swe-context-v1 bundle retains the heredoc repair, bounds the API history, reserves output/thinking tokens and restores Gemma reasoning history. Original prompts, tools, parser and full native traces remain. "
            if policy == "swe-context-v1"
            else "The declared heredoc-v1 repair preserves complete command bytes through the original ReX raw-command fallback; its before/after source hashes are frozen. "
            if policy == "heredoc-v1"
            else "The declared context-v1 API view bounds observations and evicts complete old action groups; original prompts, tools, parser and full native traces remain. "
            if policy is not None
            else "No ADK prompt, tool loop, compaction or continuation is injected. "
        )
        + "The official local task setup and verifier remain unchanged.\n\n"
        + f"Hypothesis: {plan['hypothesis']}.\n\nDecision rule: {plan['selection_rule']}\n\n"
        "Declared substitutions:\n\n"
        + "".join(f"- {change}\n" for change in connector["changes"])
        + "\n"
        "The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot "
        "enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; "
        "there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is "
        "a full-system measurement without an equal-budget component claim.\n\n"
        "All dev75 observations are required for a complete result. Selection/final are excluded. "
        "L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.\n"
    )


def register_native(method: str, evidence: Path) -> Path:
    proof = verify_native_probe(evidence, method)
    policy = proof["connector"].get("policy") or proof["connector"].get("context_policy", {}).get(
        "name"
    )
    with (ROOT / ".runtime/harness-registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        indices = [
            int(m[1])
            for path in (ROOT / "experiments").iterdir()
            if (m := re.fullmatch(r"\d{4}-\d{2}-\d{2}_(\d{3})_[a-z0-9-]+", path.name))
        ]
        suffix = f"{method}-{policy}-native" if policy is not None else f"{method}-native"
        name = f"{datetime.now(UTC):%Y-%m-%d}_{max(indices, default=0) + 1:03d}_{suffix}"
        run = ROOT / "experiments" / name
        run.mkdir()
        populate_native(run, method, diagnostic=False, evidence=evidence, policy=policy)
        index = ROOT / "experiments/README.md"
        row = f"| [{name}]({name}/experiment.md) | cv_v1 dev, native unseeded | 75 planned | [Status]({name}/metrics.json) | pending |\n"
        index.write_text(
            index.read_text().replace(
                "|---|---|---:|---|---|\n", "|---|---|---:|---|---|\n" + row, 1
            )
        )
        return run


async def evaluate_native_task(
    run: Path, task: Any, audit: RequestAudit, remaining_s: float
) -> dict[str, Any]:
    from swegemma.config import EvalConfig  # ty: ignore[unresolved-import]
    from swegemma.context import SwegemmaContext  # ty: ignore[unresolved-import]
    from swegemma.evaluate import Evaluator  # ty: ignore[unresolved-import]

    directory = run / "artifacts/replicate-0" / task.instance_id
    attempt = next_attempt(directory)
    wheels, fingerprint = verified_task_wheels(task.instance_id, WHEEL_PROFILES)
    configure_wheel_cache(fingerprint)
    audit.activate(attempt / "http_requests.jsonl", None, require_sample=False)
    config = EvalConfig(
        tasks_path=run / "artifacts/evaluator_tasks.jsonl",
        snapshots_dir=ROOT / "data/snapshots",
        results_dir=attempt / "evaluator",
        submission_dir=run / "config",
        models=None,
        image=HEALTH_IMAGE,
        sandbox="docker",
        wheels_dir=wheels,
        max_time_minutes=None,
        max_tool_calls=None,
        max_turns=None,
        display_mode="quiet",
    )
    evaluator = Evaluator(config)
    enable_data_storage(
        evaluator.sandbox,
        exclude_httpbin_extras=task.repo != "psf/requests",
        httpbin_wheel=pinned_httpbin_wheel(task.instance_id, WHEEL_PROFILES),
    )
    context = SwegemmaContext(
        docker_manager=evaluator.sandbox,
        container_id="",
        task=task,
        problem_statement=task.problem_statement,
        repo=task.repo,
        budget=config.budget,
        harness=config.harness,
    )

    async def phase_one(*args: Any, **kwargs: Any) -> Any:
        return await native_phase_one(
            evaluator,
            *args,
            run=run,
            attempt=attempt,
            api_base=f"http://127.0.0.1:{audit.server.server_port}/v1",
            remaining_s=remaining_s,
            **kwargs,
        )

    evaluator._run_agent_sandbox = phase_one
    start = time.perf_counter()
    try:
        result = await evaluator.evaluate_task(task, context=context)
        raw = result.model_dump(mode="json", exclude={"trace"})
    except Exception as error:
        raw = {
            "instance_id": task.instance_id,
            "resolved": False,
            "agent_patch": "",
            "test_exit_code": -1,
            "error_message": f"Container setup/evaluator exception: {type(error).__name__}: {error}",
        }
    finally:
        evaluator.sandbox.cleanup_all()
        evaluator.sandbox.client.close()
    write_json(attempt / "result.json", raw, exclusive=True)
    phase_path = attempt / "phase_one.json"
    phase = (
        json.loads(phase_path.read_text())["wall_s"]
        if phase_path.exists()
        else time.perf_counter() - start
    )
    native_path = attempt / "native/result.json"
    native = json.loads(native_path.read_text()) if native_path.exists() else {}
    outcome, bucket = classify_result(raw)
    health = json.loads((run / "config/health_manifest.json").read_text())["tasks"][
        task.instance_id
    ]
    row = {
        "instance_id": task.instance_id,
        "repo": task.repo,
        "base_commit": task.base_commit,
        "seed": None,
        "replicate_id": 0,
        "resolved": bool(raw["resolved"]),
        "outcome": outcome,
        "env_healthy": health["env_healthy"],
        "agent_wall_s": context.agent_elapsed_seconds,
        "setup_wall_s": max(0.0, phase - context.agent_elapsed_seconds),
        "phase1_wall_s": phase,
        "total_wall_s": time.perf_counter() - start,
        "n_tool_calls": context.tool_calls_used,
        "n_model_calls": context.llm_calls_used,
        "input_tokens": native.get("input_tokens"),
        "output_tokens": native.get("output_tokens"),
        "max_context_tokens": native.get("max_context_tokens"),
        "failure_bucket": bucket,
        "error": raw.get("error_message") or raw.get("error"),
        "log_path": str((attempt / "native/trajectory.json").relative_to(run)),
        "evaluator_result_path": str((attempt / "result.json").relative_to(run)),
        "http_request_count": audit.requests,
        "http_sampling_errors": list(audit.errors),
        "compatibility_error": bool(native.get("compatibility_error")),
        "context_policy_stats": native.get("context_policy_stats"),
        "token_usage_note": native.get("token_usage_note"),
        "finished_at_utc": timestamp(),
    }
    write_json(directory / "observation.json", row, exclusive=True)
    return row


def execute_native(run: Path, *, port: int, audit_port: int) -> None:
    with (run / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _execute_native(run, port=port, audit_port=audit_port)


def _execute_native(run: Path, *, port: int, audit_port: int) -> None:
    from adk_submission import VllmConfig, VllmServer  # ty: ignore[unresolved-import]
    from swegemma.models import load_tasks  # ty: ignore[unresolved-import]

    plan = verify_snapshot(run)
    preflight()
    if os.environ["CUDA_VISIBLE_DEVICES"] != plan["hardware"]["cuda_visible_devices"]:
        raise ValueError("Native GPU differs from registration")
    for relative, digest in plan["source_hashes"].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError(f"Native connector changed after registration: {relative}")
    os.environ.update(LOCAL_DISTRIBUTED_ENV)
    os.environ.setdefault("VLLM_RPC_BASE_PATH", "/tmp")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    status_path = run / ("status.json" if plan["eval_protocol"] == "smoke" else "metrics.json")
    status = json.loads(status_path.read_text())
    ids = (run / "splits/eval_ids.txt").read_text().splitlines()
    rows = observations(run, ids, [0], key_name="replicate_id")
    selected = [
        line
        for line in (ROOT / "data/tasks.jsonl").read_text().splitlines()
        if json.loads(line)["instance_id"] in ids
    ]
    task_file = run / "artifacts/evaluator_tasks.jsonl"
    if not task_file.exists():
        task_file.write_text("\n".join(selected) + "\n")
    tasks = {task.instance_id: task for task in load_tasks(task_file)}
    server = VllmServer(
        VllmConfig(
            model=str(MODEL),
            host="127.0.0.1",
            port=port,
            max_model_len=32768,
            dtype="bfloat16",
            gpu_memory_utilization=0.90,
            enable_lora=False,
            tensor_parallel_size=1,
            startup_timeout=1200,
            tool_call_parser="gemma4",
            reasoning_parser="gemma4",
            enable_auto_tool_choice=True,
        )
    )
    session = run / "logs" / f"session-{datetime.now(UTC):%Y%m%dT%H%M%S%f}"
    session.mkdir()
    server.log_path = str(session / "vllm.log")
    overlay, record = verified_serving_overlay()
    apply_serving_overlay(server, overlay)
    write_json(session / "serving_overlay.json", record, exclusive=True)
    audit = RequestAudit(audit_port, f"http://127.0.0.1:{port}")
    status.update(
        status="running",
        pid=os.getpid(),
        started_at_utc=status.get("started_at_utc") or timestamp(),
    )
    write_json(status_path, status)
    used = float(status.get("phase_one_used_s", 0.0))
    try:
        start = time.perf_counter()
        server.start()
        used += time.perf_counter() - start
        audit.start()
        with httpx.Client(trust_env=False) as client:
            served = client.get(f"http://127.0.0.1:{port}/v1/models").json()["data"]
        if str(MODEL) not in [model["id"] for model in served]:
            raise ValueError("Native connector model is not served")
        seen = {row["instance_id"] for row in rows}
        for iid in ids:
            if iid in seen:
                continue
            remaining = plan["native_connector"]["batch_phase_one_limit_s"] - used
            if remaining <= 0:
                raise TimeoutError("Native phase-one batch cap exhausted")
            status["current_observation"] = iid
            write_json(status_path, status)
            row = asyncio.run(evaluate_native_task(run, tasks[iid], audit, remaining))
            rows.append(row)
            used += row["phase1_wall_s"]
            (run / "per_task.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            status.update(
                phase_one_used_s=used,
                progress={"completed": len(rows), "planned": len(ids), "partial": True},
            )
            write_json(status_path, status)
            if row["compatibility_error"]:
                raise NativeTransportError(row["error"])
            print(
                json.dumps(
                    {
                        "instance_id": iid,
                        "outcome": row["outcome"],
                        "completed": len(rows),
                        "planned": len(ids),
                    }
                ),
                flush=True,
            )
        health = json.loads((run / "config/health_manifest.json").read_text())
        derived = summarize(
            cast(list[EvaluationRow], rows),
            ids,
            [],
            health_manifest=health,
            diagnostic_repos=["encode/httpx"],
            replicates=[0],
        )
        status.update(
            status="done",
            incomplete=False,
            derived=derived,
            decision="inconclusive",
            finished_at_utc=timestamp(),
            phase_one_used_s=used,
            progress={"completed": len(rows), "planned": len(ids), "partial": False},
        )
        if plan["eval_protocol"] == "dev":
            with (run / "experiment.md").open("a") as report:
                report.write(
                    "\nCompleted all dev75 observations. Execution outcomes and native token/tool/time "
                    "costs are in metrics.json and per_task.jsonl. This full-system comparison is "
                    "descriptive; differing recipes and unseeded sampling do not establish a component gain.\n"
                )
            index = ROOT / "experiments/README.md"
            index.write_text(
                index.read_text().replace(
                    f"| 75 planned | [Status]({run.name}/metrics.json) | pending |",
                    f"| 75/75 | [Metrics]({run.name}/metrics.json) | inconclusive |",
                )
            )
    except BaseException as error:
        status.update(
            status="invalid" if isinstance(error, NativeTransportError) else "aborted",
            incomplete=True,
            decision="inconclusive",
            error=f"{type(error).__name__}: {error}",
            finished_at_utc=timestamp(),
        )
        raise
    finally:
        write_json(status_path, status)
        if audit.thread.is_alive():
            audit.stop()
        else:
            audit.server.server_close()
        server.stop()


def native_probe(
    method: str,
    *,
    port: int,
    audit_port: int,
    probe_ids: list[str] | None = None,
    policy: str | None = None,
) -> Path:
    run = create_diagnostic("native-harness")
    populate_native(run, method, diagnostic=True, probe_ids=probe_ids, policy=policy)
    ids = (run / "splits/eval_ids.txt").read_text().splitlines()
    print(json.dumps({"method": method, "probe": str(run)}), flush=True)
    execute_native(run, port=port, audit_port=audit_port)
    rows = observations(run, ids, [0], key_name="replicate_id")
    if len(rows) != len(ids) or any(
        row["http_request_count"] == 0 or row["n_tool_calls"] == 0 for row in rows
    ):
        raise ValueError(
            "Native compatibility needs an observed model request and native tool action"
        )
    result_path = run / rows[0]["log_path"]
    result = json.loads((result_path.parent / "result.json").read_text())
    if policy in {"context-v1", "swe-context-v1", "swe-environment-v1"}:
        for row in rows:
            attempt = run / row["evaluator_result_path"]
            measured = json.loads((attempt.parent / "native/result.json").read_text())
            stats = measured.get("context_policy_stats", {})
            maximum = (
                CONTEXT_POLICY["context_tokens"]
                - CONTEXT_POLICY["output_tokens"]
                - CONTEXT_POLICY["prompt_margin_tokens"]
            )
            if stats.get("queries", 0) < 1 or stats.get("max_prompt_tokens", maximum + 1) > maximum:
                raise ValueError("Context compatibility needs an observed bounded native query")
            payloads = [
                json.loads(line)["request"]
                for line in (attempt.parent / "http_requests.jsonl").read_text().splitlines()
            ]
            for payload in payloads:
                if (
                    payload.get("max_tokens") != CONTEXT_POLICY["output_tokens"]
                    or payload.get("thinking_token_budget") != CONTEXT_POLICY["thinking_tokens"]
                    or payload.get("chat_template_kwargs", {}).get("enable_thinking") is not True
                ):
                    raise ValueError("Context policy output/thinking settings did not reach HTTP")
            if policy in {"swe-context-v1", "swe-environment-v1"}:
                bridge_stats = measured.get("gemma_reasoning_bridge_stats", {})
                if bridge_stats.get("reasoning_responses", 0) < 1 or not any(
                    message.get("role") == "assistant" and message.get("reasoning")
                    for payload in payloads
                    for message in payload["messages"]
                ):
                    raise ValueError("SWE Gemma reasoning must round-trip into actual HTTP history")
            if policy == "swe-environment-v1":
                verify_swe_environment(attempt.parent / "native")
    if method == "agentless":
        for row in rows:
            measured = json.loads((run / row["log_path"]).with_name("result.json").read_text())
            baseline = measured.get("visible_regression_baseline", {})
            if (
                not measured.get("native_recipe_complete")
                or baseline.get("passing_tests", 0) < 1
                or baseline.get("returncode") not in {0, 1}
            ):
                raise ValueError(
                    "Agentless compatibility requires the entire sampling/reranking recipe and a nonempty collected baseline for every probe task"
                )
            if policy in {"agentless-context-v1", "agentless-structure-v2"}:
                plan_policy = (
                    AGENTLESS_STRUCTURE_POLICY
                    if policy == "agentless-structure-v2"
                    else AGENTLESS_CONTEXT_POLICY
                )
                stats = measured.get("agentless_context_stats", {})
                if (
                    stats.get("queries", 0) < 1
                    or stats.get("max_reserved_context_tokens", 32769) > 32768
                ):
                    raise ValueError(
                        "Agentless context compatibility requires bounded native queries"
                    )
                attempt = run / row["log_path"]
                events = [
                    json.loads(line)
                    for line in (attempt.parent / "context_events.jsonl").read_text().splitlines()
                ]
                payloads = [
                    json.loads(line)["request"]
                    for line in (attempt.parent.parent / "http_requests.jsonl")
                    .read_text()
                    .splitlines()
                ]
                by_hash = {event["request_sha256"]: event for event in events}
                seen = set()
                for payload in payloads:
                    digest = hashlib.sha256(
                        json.dumps(payload, sort_keys=True).encode()
                    ).hexdigest()
                    if digest not in by_hash or payload.get("model") != str(MODEL):
                        raise ValueError(
                            "Agentless context events must match actual Gemma HTTP requests"
                        )
                    event = by_hash[digest]
                    seen.add(digest)
                    expected = (
                        plan_policy["repair_output_tokens"]
                        if event["stage"] == "agentless.repair.repair"
                        else plan_policy["reproduction_output_tokens"]
                        if event["stage"] == "agentless.test.generate_reproduction_tests"
                        else plan_policy.get(
                            "localization_output_tokens", event["native_output_tokens"]
                        )
                        if event["stage"] == "agentless.fl.localize"
                        else event["native_output_tokens"]
                    )
                    if payload.get("max_tokens") != expected:
                        raise ValueError("Agentless stage output allowance did not reach HTTP")
                if seen != set(by_hash):
                    raise ValueError("Agentless prepared query never reached actual HTTP")
                if policy == "agentless-structure-v2":
                    if measured.get("agentless_structure_policy") != AGENTLESS_STRUCTURE_POLICY:
                        raise ValueError(
                            "Agentless structural recovery policy did not reach the worker"
                        )
                    for directory in ("related", "locations"):
                        sidecar = attempt.parent / directory / "loc_outputs.recovery.json"
                        if not sidecar.is_file():
                            raise ValueError(
                                "Agentless localization recovery lacks its original/effective audit"
                            )
    if method == "repograph-agentless":
        from gemma4_agent.harnesses.native_repograph_agentless import native_recipe

        for row in rows:
            attempt = (run / row["evaluator_result_path"]).parent
            output = attempt / "native"
            measured = json.loads((output / "result.json").read_text())
            graph = measured.get("graph_manifest", {})
            stages = json.loads((output / "stages.json").read_text())
            expected = native_recipe(output)
            if (
                not measured.get("native_recipe_complete")
                or graph.get("n_tags", 0) < 1
                or graph.get("n_nodes", 0) < 1
                or [(stage["module"], stage["arguments"]) for stage in stages] != expected
                or not all(stage["completed"] for stage in stages)
                or len(list((output / "repairs").glob("output_*_normalized.jsonl"))) != 10
            ):
                raise ValueError(
                    "RepoGraph compatibility requires complete native graph and ten-sample recipe"
                )
            events = [
                json.loads(line)
                for line in (output / "context_events.jsonl").read_text().splitlines()
            ]
            payloads = [
                json.loads(line)["request"]
                for line in (attempt / "http_requests.jsonl").read_text().splitlines()
            ]
            by_hash = {event["request_sha256"]: event for event in events}
            if not payloads or any(event["reserved_context_tokens"] > 32768 for event in events):
                raise ValueError("RepoGraph compatibility requires actual requests bounded by 32k")
            for payload in payloads:
                event = by_hash.get(
                    hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                )
                if (
                    event is None
                    or payload.get("model") != str(MODEL)
                    or payload.get("max_tokens") != event["max_tokens"]
                    or payload.get("n") != event["n"]
                    or payload.get("temperature") != event["temperature"]
                ):
                    raise ValueError("RepoGraph stage requests must match actual Gemma HTTP")
            for path, digest in measured["prompt_sha256"].items():
                if digest != sha256(run / "config/upstream" / path):
                    raise ValueError(
                        "RepoGraph native prompt source differs from the frozen upstream"
                    )
            if policy == "repograph-context-v1":
                views = measured.get("localization_views", {})
                if views.get("policy") != REPOGRAPH_CONTEXT_POLICY or any(
                    view["adapted_tokens"] > REPOGRAPH_CONTEXT_POLICY["skeleton_tokens"]
                    for view in views.get("views", [])
                ):
                    raise ValueError(
                        "RepoGraph localization adaptation lacks bounded view evidence"
                    )
    if method == "qwen-code":
        for row in rows:
            attempt = run / row["evaluator_result_path"]
            measured = json.loads((attempt.parent / "native/result.json").read_text())
            if measured.get("native_exit_status") != "success":
                raise ValueError(
                    "Qwen Code compatibility requires original CLI successful completion"
                )
            if policy in {"qwen-context-v1", "qwen-goal-v2"}:
                manifest = json.loads(
                    (attempt.parent / "native/qwen_context_patch.json").read_text()
                )
                if measured.get("qwen_context_patch") != manifest:
                    raise ValueError("Qwen context result differs from its observed bundle patch")
                verify_qwen_context_patch(
                    run / "config/assets/qwen-code/qwen-code-linux-x64.tar.gz", manifest
                )
            if policy == "qwen-goal-v2":
                goals = measured.get("goal_states", [])
                if measured.get("qwen_goal_policy") != QWEN_GOAL_POLICY or not any(
                    state.get("goal", {}).get("status") == "active" for state in goals
                ):
                    raise ValueError("Qwen compatibility requires an observed original active Goal")
            for line in (attempt.parent / "http_requests.jsonl").read_text().splitlines():
                payload = json.loads(line)["request"]
                if payload.get("model") != str(MODEL):
                    raise ValueError("Every Qwen Code model request must use the local Gemma model")
    if method == "opencode":
        for row in rows:
            attempt = run / row["evaluator_result_path"]
            measured = json.loads((attempt.parent / "native/result.json").read_text())
            if (
                not measured.get("native_recipe_complete")
                or measured.get("native_exit_status") != "success"
            ):
                raise ValueError(
                    "OpenCode compatibility requires completed original CLI and session"
                )
            payloads = [
                json.loads(line)["request"]
                for line in (attempt.parent / "http_requests.jsonl").read_text().splitlines()
            ]
            for payload in payloads:
                if payload.get("model") != str(MODEL):
                    raise ValueError("Every OpenCode model request must use the local Gemma model")
            prompt_path = "packages/opencode/src/session/prompt/default.txt"
            original = run / "config/upstream" / prompt_path
            if measured.get("prompt_sha256", {}).get(prompt_path) != sha256(original) or not any(
                original.read_text().strip() in message.get("content", "")
                for payload in payloads
                for message in payload["messages"]
                if isinstance(message.get("content"), str)
            ):
                raise ValueError("OpenCode original default prompt did not reach actual HTTP")
    if method == "openhands":
        for row in rows:
            attempt = run / row["evaluator_result_path"]
            measured = json.loads((attempt.parent / "native/result.json").read_text())
            if (
                not measured.get("native_recipe_complete")
                or measured.get("native_critic_attempts", 0) < 1
                or measured.get("public_skills_count", 0) < 1
                or measured.get("native_workspace_attempts", 0) < 1
                or measured.get("error") is not None
            ):
                raise ValueError("OpenHands compatibility requires the complete original recipe")
            for line in (attempt.parent / "http_requests.jsonl").read_text().splitlines():
                if json.loads(line)["request"].get("model") != str(MODEL):
                    raise ValueError("Every OpenHands model request must use local Gemma")
    if policy in {"provider-budget-v1", "qwen-context-v1", "qwen-goal-v2", "opencode-window-v2"}:
        for row in rows:
            attempt = (run / row["evaluator_result_path"]).parent
            payloads = [
                json.loads(line)["request"]
                for line in (attempt / "http_requests.jsonl").read_text().splitlines()
            ]
            verify_provider_budget_audit(
                attempt / "native",
                payloads,
                PROVIDER_WINDOW_POLICY if policy == "opencode-window-v2" else None,
            )
            if policy == "opencode-window-v2":
                measured = json.loads((attempt / "native/result.json").read_text())
                if measured.get("opencode_window_policy") != OPENCODE_WINDOW_POLICY:
                    raise ValueError(
                        "OpenCode bounded window policy did not reach the native worker"
                    )
    plan = json.loads((run / "run.json").read_text())
    proof = {
        "method": method,
        "upstream_sha256": plan["upstream"]["tree_sha256"],
        "connector": plan["native_connector"],
        "source_hashes": plan["source_hashes"],
        "native_classes": result["native_classes"],
        "prompt_sha256": result["prompt_sha256"],
        "http_request_count": sum(row["http_request_count"] for row in rows),
        "n_tool_calls": sum(row["n_tool_calls"] for row in rows),
        "task_ids": ids,
        "status": "passed",
        "result_sha256": sha256(result_path.parent / "result.json"),
        "trajectory_sha256": sha256(result_path),
        "scope": "Runtime compatibility only; no quality or transfer claim",
    }
    write_json(run / "proof.json", proof, exclusive=True)
    return run


def verify_native_probe(run: Path, method: str) -> dict[str, Any]:
    plan = verify_snapshot(run)
    proof = json.loads((run / "proof.json").read_text())
    if (
        plan["eval_protocol"] != "smoke"
        or plan["method"] != method
        or proof["method"] != method
        or proof["status"] != "passed"
        or proof["http_request_count"] < 1
        or proof["n_tool_calls"] < 1
    ):
        raise ValueError("Missing matching native compatibility evidence")
    return proof
