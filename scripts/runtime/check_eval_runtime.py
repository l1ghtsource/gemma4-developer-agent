import json
import os
import shutil
import subprocess
from datetime import UTC, datetime

from scripts.runtime.runtime_tools import IMAGE, ROOT, checked_output, sha256

IMPORT_PROBE = """
import importlib.metadata as metadata
import torch
import vllm._C
import xgrammar
from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
from vllm.model_executor.models.interfaces import SupportsLoRA
assert SupportsLoRA in Gemma4ForConditionalGeneration.__mro__
assert Gemma4ForConditionalGeneration.supports_lora
assert torch.version.cuda == '12.8', torch.version.cuda
assert xgrammar.Grammar.builtin_json_grammar() is not None
for name in ('torch', 'vllm', 'swegemma', 'adk-submission', 'adk-eval-core',
             'google-adk', 'transformers', 'xgrammar', 'litellm'):
    print(name, metadata.version(name))
print('Native imports and Gemma4 SupportsLoRA verified; no inference executed.')
"""

COMPILER_PROBE = """
from pathlib import Path
from adk_submission import VllmConfig, VllmServer, compile_submission, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig
from swegemma.context import SwegemmaContext
from swegemma.models import resolve_swegemma_adapter
from swegemma.models.discovery import validate_single_declared_model
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
submission = (Path(__file__).parent / 'sample_submission').resolve()
adapters = discover_adapters(str(submission), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
server = VllmServer(VllmConfig(model='/not-loaded/model'), adapter_manifest=adapters)
models = server.create_model_registry(
    aliases=[validate_single_declared_model(submission)], model_prefix='openai/', api_key='EMPTY')
context = SwegemmaContext(problem_statement='Synthetic compiler probe; no real task')
cfg = EvalConfig(tasks_path=Path('/not-opened/tasks.jsonl'), snapshots_dir=Path('/not-opened'),
    results_dir=Path('/not-written'), submission_dir=submission, models=models,
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
        token_threshold=14336, event_retention_size=5))
agent = compile_submission(submission, tool_registry=context.create_tools(), model_registry=models,
    limits=cfg.limits, generation_constraints=cfg.generation_constraints,
    adapter_manifest=adapters,
    adapter_resolver_fn=lambda base, info: resolve_swegemma_adapter(base, info, model_registry=models))
assert agent.name == 'swe_baseline_agent'
assert '--enable-lora' in server.build_cmd()
print('Official sample compiled; adapter registry and evaluator config constructed.')
print('No endpoint, CUDA model, real issue or gold/test patch was loaded.')
"""


def main() -> None:
    now = datetime.now(UTC)
    exp_id = f"{now:%Y-%m-%d}_001_runtime-readiness-{now:%H%M%S}"
    run = ROOT / "experiments" / exp_id
    run.mkdir()
    for name in ("config", "logs", "artifacts", "splits"):
        (run / name).mkdir()
    shutil.copytree(ROOT / "data/sample_submission", run / "config/sample_submission")
    for relative in (
        "runtime/eval.lock",
        "runtime/official.constraints",
        "runtime/overrides.txt",
        "runtime/sandbox.lock",
        "runtime/Dockerfile.sandbox",
        "scripts/__init__.py",
        "scripts/runtime/__init__.py",
        "scripts/runtime/check_eval_runtime.py",
        "scripts/runtime/runtime_tools.py",
        "third_party/wheelhouse/download_manifest.json",
    ):
        target = run / "config" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    for name, code in (("imports", IMPORT_PROBE), ("compiler", COMPILER_PROBE)):
        (run / "config" / f"{name}.py").write_text(code.strip() + "\n")
    commands = {
        "dependencies": [
            str(ROOT / "third_party/tools/uv/uv-x86_64-unknown-linux-gnu/uv"),
            "pip",
            "check",
            "--python",
            str(ROOT / ".venv-eval/bin/python"),
        ],
        "imports": [str(ROOT / ".venv-eval/bin/python"), str(run / "config/imports.py")],
        "compiler": [str(ROOT / ".venv-eval/bin/python"), str(run / "config/compiler.py")],
        "sandbox": [
            "docker",
            "run",
            "--rm",
            "--network=none",
            IMAGE,
            "sh",
            "-c",
            "git --version && patch --version | head -1 && protoc --version && pigz --version && python -c 'import sys, pytest, imp, telnetlib; assert sys.version_info[:2] == (3, 13); print(pytest.__version__)'",
        ],
    }
    registration = {
        "schema_version": "experiment_v2",
        "exp_id": exp_id,
        "phase": "A",
        "run_type": "compatibility",
        "eval_protocol": "none",
        "split_id": "cv_v1",
        "hypothesis": "Pinned offline runtime imports, compiles sample and provides sandbox tools",
        "single_change": "Bundled initial Linux environment; no solve-gain claim",
        "parent_exp": None,
        "seeds": [],
        "task_ids": [],
        "health_manifest_sha256": None,
        "health_manifest_reason": "No real task or execution verifier is run",
        "git_commit": checked_output("git", "rev-parse", "HEAD"),
        "commands": commands,
        "docker_digest": checked_output("docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"),
        "config_hashes": {
            str(p.relative_to(run)): sha256(p)
            for p in sorted((run / "config").rglob("*"))
            if p.is_file()
        },
        "solver_artifacts": [],
        "solver_artifacts_reason": "Sample is compiled only; no scored solver executes",
        "research_context": [
            {"path": str(p.relative_to(ROOT)), "sha256": sha256(p)}
            for name in ("startup.md", "experiments.md", "validation.md")
            if (p := ROOT / "skills/gemma4-developer-agent" / name).is_file()
        ],
        "selection_rule": "All probes pass; permit only the declared XGrammar metadata exception",
        "registered_at_utc": now.isoformat(),
    }
    (run / "run.json").write_text(json.dumps(registration, indent=2) + "\n")
    (run / "metrics.json").write_text(
        json.dumps(
            {
                "schema_version": "experiment_v2",
                "status": "planned",
                "derived": None,
                "incomplete": True,
            }
        )
        + "\n"
    )
    (run / "experiment.md").write_text(
        f"# {exp_id}\n\nRegistered offline runtime compatibility probes. "
        "See run.json for input hashes and commands, probes.jsonl for observations and logs/ for outputs. "
        "No model inference, task feedback, environment health mask, LoRA effect or solve gain is established.\n"
    )
    index = ROOT / "experiments/README.md"
    text = index.read_text()
    index.write_text(
        text
        + f"\n- [{exp_id}]({exp_id}/experiment.md): runtime readiness; lifecycle and decision in metrics.json.\n"
    )
    (run / "metrics.json").write_text(
        json.dumps(
            {
                "schema_version": "experiment_v2",
                "status": "running",
                "derived": None,
                "incomplete": True,
                "started_at_utc": datetime.now(UTC).isoformat(),
            }
        )
        + "\n"
    )
    observations = []
    environment = os.environ.copy()
    environment.update(
        LITELLM_LOCAL_MODEL_COST_MAP="True", OTEL_SDK_DISABLED="true", TRANSFORMERS_NO_TF="1"
    )
    for name, command in commands.items():
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=300,
                check=False,
                env=environment,
            )
        except subprocess.TimeoutExpired:
            result = subprocess.CompletedProcess(command, 124, "", "Probe exceeded 300 seconds")
        output = result.stdout + result.stderr
        (run / "logs" / f"{name}.log").write_text(output)
        exceptions = [line for line in output.splitlines() if "The package" in line]
        known_exception = (
            name == "dependencies"
            and result.returncode == 1
            and len(exceptions) == 1
            and all(term in exceptions[0] for term in ("xgrammar", "transformers", "5.13.1"))
        )
        status = (
            "metadata_exception"
            if known_exception
            else "pass"
            if result.returncode == 0
            else "fail"
        )
        observations.append(
            {
                "probe": name,
                "exit_code": result.returncode,
                "outcome": status,
                "log_path": f"logs/{name}.log",
            }
        )
        (run / "probes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in observations))
        print(name, status)
    passed = all(row["outcome"] != "fail" for row in observations)
    metrics = {
        "schema_version": "experiment_v2",
        "status": "done",
        "incomplete": False,
        "derived": None,
        "decision": "keep" if passed else "reject",
        "decision_reason": "Infrastructure gates only; model/task/HTTP sampling/adapter effects remain untested",
        "finished_at_utc": datetime.now(UTC).isoformat(),
    }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("Run artifacts:", run)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
