import json
import os
import re
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

from gemma4_agent.evaluation.http_observer import HttpObserver
from gemma4_agent.evaluation.l4_clock import L4Clock, install_pacing
from gemma4_agent.traces.environment import install_task_setup
from gemma4_agent.traces.tasks import TaskRecord, organizer_row

MODEL_ALIAS = "gemma-4-31b-it-qat-w4a16-ct"
MODEL_LINE = re.compile(r"^model:\s*(\S+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Profile:
    name: str
    max_time_minutes: float
    max_tool_calls: int
    max_turns: int
    timeout_seconds: int
    temperature: float


BOUNDED = Profile("bounded", 6.0, 40, 60, 60, 0.2)
UNBOUNDED = Profile("unbounded", 30.0, 150, 200, 300, 0.6)


def link_adapter_weights(root: Path) -> Callable[[str, str], str]:
    """A `copytree` copy function that hard-links adapter weights under `root` and copies the rest."""

    def copy(source: str, target: str) -> str:
        parts = Path(source).relative_to(root).parts
        if parts[0] == "adapters" and parts[-1].endswith(".safetensors"):
            try:
                os.link(source, target)
            except OSError:
                pass
            else:
                return target
        return shutil.copy2(source, target)

    return copy


def write_submission(source: Path, target: Path, profile: Profile) -> None:
    """Copy a packaged agent and change only its budget and root temperature.

    Adapter weights are hard-linked, not copied: each job would otherwise hold its own
    copy of up to 3 GiB. The files rewritten below are copies, never links.
    """
    shutil.copytree(source, target, copy_function=link_adapter_weights(source))
    budget = {
        "evaluation": {
            "max_time_minutes": profile.max_time_minutes,
            "max_tool_calls": profile.max_tool_calls,
            "max_turns": profile.max_turns,
            "timeout_seconds": profile.timeout_seconds,
        }
    }
    (target / "eval_config.yaml").write_text(yaml.safe_dump(budget, sort_keys=False))
    sampling_path = target / "configs/sampling.yaml"
    sampling = yaml.safe_load(sampling_path.read_text())
    sampling["temperature"] = profile.temperature
    sampling_path.write_text(yaml.safe_dump(sampling, sort_keys=False))


@dataclass(frozen=True)
class Phase1Result:
    patch: str
    error: str | None
    tool_calls: int
    model_calls: int
    agent_virtual_s: float
    model_l4_s: float
    clock_complete: bool
    usages: tuple[tuple[int, int], ...]
    http_errors: tuple[str, ...]

    @property
    def command_seconds(self) -> float:
        return max(0.0, self.agent_virtual_s - self.model_l4_s)


def compaction_prefix() -> str:
    from google.adk.apps.llm_event_summarizer import (  # ty: ignore[unresolved-import]
        LlmEventSummarizer,
    )

    return LlmEventSummarizer._DEFAULT_PROMPT_TEMPLATE.split("{conversation_history}")[0]


def adapter_manifest(submission: Path) -> Any:
    """The package's adapters as the official harness discovers them."""
    from adk_submission import discover_adapters  # ty: ignore[unresolved-import]
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS  # ty: ignore[unresolved-import]

    return discover_adapters(str(submission), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)


def declared_model(submission: Path) -> str | None:
    """The top-level `model:` of the package's agent.yaml, if any.

    `!include` tags keep the file from loading as YAML; multi-agent packages declare their
    models in sub-agent files instead.
    """
    match = MODEL_LINE.search((submission / "agent.yaml").read_text())
    return match.group(1) if match else None


def registered_names(adapters: Iterable[str], declared: str | None) -> list[str]:
    """What to register besides MODEL_ALIAS: each adapter and the declared model, once each."""
    return sorted({*adapters, *([declared] if declared else [])} - {MODEL_ALIAS})


def register_models(models: Any, names: list[str], make_model: Callable[[str], Any]) -> None:
    """Register the base model and each adapter; vLLM serves an adapter under its own name."""
    models.register(MODEL_ALIAS, make_model(MODEL_ALIAS))
    for name in names:
        models.register(name, make_model(name))


async def run_phase1(
    task: TaskRecord,
    submission: Path,
    output: Path,
    port: int,
    transport: httpx.AsyncBaseTransport | None = None,
    *,
    hint: str = "",
) -> Phase1Result:
    """Run container A once through the official harness; return its patch and usage.

    A hint reaches the agent only through the organizer row's `hints_text`. Replays never pass one.
    """
    from adk_submission import ModelRegistry, validate_directory  # ty: ignore[unresolved-import]
    from google.adk.agents.context_cache_config import (  # ty: ignore[unresolved-import]
        ContextCacheConfig,
    )
    from google.adk.apps._configs import EventsCompactionConfig  # ty: ignore[unresolved-import]
    from google.adk.models.lite_llm import LiteLlm  # ty: ignore[unresolved-import]
    from openai import AsyncOpenAI  # ty: ignore[unresolved-import]
    from swegemma.config import (  # ty: ignore[unresolved-import]
        EvalConfig,
        EvaluationBudget,
        HarnessLimits,
    )
    from swegemma.context import SwegemmaContext  # ty: ignore[unresolved-import]
    from swegemma.evaluate import Evaluator  # ty: ignore[unresolved-import]
    from swegemma.models import load_tasks  # ty: ignore[unresolved-import]

    output.mkdir(parents=True, exist_ok=False)
    task_file = output / "task.jsonl"
    task_file.write_text(json.dumps(organizer_row(task, hint)) + "\n")
    swe_task = load_tasks(task_file)[0]
    snapshot = output / "snapshots" / f"{task.instance_id}.tgz"
    snapshot.parent.mkdir()
    snapshot.write_bytes(b"")
    validate_directory(submission)
    budgets = yaml.safe_load((submission / "eval_config.yaml").read_text())["evaluation"]
    sampling = yaml.safe_load((submission / "configs/sampling.yaml").read_text())
    audit = HttpObserver(output, sampling, compaction_prefix())
    if transport is None:
        http_client = audit.client()
    else:
        http_client = httpx.AsyncClient(
            transport=transport,
            timeout=1900,
            trust_env=False,
            event_hooks={"request": [audit.request], "response": [audit.response]},
        )

    class SharedProviderClient(AsyncOpenAI):
        def __deepcopy__(self, memo: dict[int, Any]) -> "SharedProviderClient":
            memo[id(self)] = self
            return self

    base_url = f"http://127.0.0.1:{port}/v1"
    provider = SharedProviderClient(
        api_key="EMPTY", base_url=base_url, http_client=http_client, timeout=1900, max_retries=0
    )

    def make_model(name: str) -> Any:
        return LiteLlm(
            model="openai/" + name,
            api_base=base_url,
            api_key="EMPTY",
            client=provider,
            timeout=1900,
            num_retries=0,
        )

    adapters = adapter_manifest(submission)
    models = ModelRegistry()
    register_models(
        models, registered_names(adapters.adapters, declared_model(submission)), make_model
    )
    clock = L4Clock()
    install_pacing(clock)
    install_task_setup(task.repo_dir)
    config = EvalConfig(
        tasks_path=task_file,
        snapshots_dir=snapshot.parent,
        results_dir=output / "evaluator",
        submission_dir=submission,
        models=models,
        budget=EvaluationBudget(
            time_minutes=budgets["max_time_minutes"],
            tool_calls=budgets["max_tool_calls"],
            turns=budgets["max_turns"],
        ),
        harness=HarnessLimits(command_timeout_seconds=budgets["timeout_seconds"]),
        sandbox="docker",
        image=task.image_name,
        display_mode="quiet",
        graph_dir=str(output / "no-graphs"),
        embeddings_dir=str(output / "no-embeddings"),
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10
        ),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=5, overlap_size=2, token_threshold=14336, event_retention_size=5
        ),
        **({"adapter_manifest": adapters} if adapters.adapters else {}),
    )
    evaluator = Evaluator(config)
    context = SwegemmaContext(
        docker_manager=evaluator.sandbox,
        container_id="",
        problem_statement=swe_task.problem_statement,
        hints_text=swe_task.hints_text or "",
        task=swe_task,
        repo=swe_task.repo,
        graph_dir=config.graph_dir,
        embeddings_dir=config.embeddings_dir,
        budget=config.budget,
        harness=config.harness,
    )
    try:
        patch, error, _ = await evaluator._run_agent_sandbox(
            swe_task, snapshot, 1, 1, context=context
        )
        virtual = context.agent_elapsed_seconds if context.agent_start_time is not None else 0.0
        return Phase1Result(
            patch=patch or "",
            error=error,
            tool_calls=context.tool_calls_used,
            model_calls=len(clock.calls),
            agent_virtual_s=virtual,
            model_l4_s=clock.model_l4_s,
            clock_complete=clock.complete,
            usages=tuple((call["prompt_tokens"], call["output_tokens"]) for call in clock.calls),
            http_errors=tuple(audit.errors),
        )
    finally:
        evaluator.sandbox.cleanup_all()
        await provider.close()
