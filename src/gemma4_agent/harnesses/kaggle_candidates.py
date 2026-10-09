import json
import re
import shutil
from pathlib import Path
from typing import Any

import yaml

from gemma4_agent.harnesses.candidates import BASIC_TOOLS, COMMON, SOURCES, agent, build_candidate
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json

METHODS = (
    "mini-swe-agent",
    "live-swe-agent",
    "swe-agent",
    "agentless",
    "openhands",
    "opencode",
    "qwen-code",
    "baseline",
)
PARENTS = {
    "mini-swe-agent": "003",
    "live-swe-agent": "009",
    "swe-agent": "013",
    "agentless": "015",
    "openhands": "014",
    "opencode": "016",
    "qwen-code": "017",
    "baseline": "001",
}
EVALUATION_BUDGETS = {
    "unlimited": {
        "max_time_minutes": None,
        "max_tool_calls": None,
        "max_turns": None,
        "timeout_seconds": 300,
    },
    "andrey": {
        "max_time_minutes": 4.5,
        "max_tool_calls": 45,
        "max_turns": 80,
        "timeout_seconds": 300,
    },
    "conservative": {
        "max_time_minutes": 4.0,
        "max_tool_calls": 40,
        "max_turns": 60,
        "timeout_seconds": 60,
    },
    "six-minute": {
        "max_time_minutes": 6.0,
        "max_tool_calls": 40,
        "max_turns": 60,
        "timeout_seconds": 60,
    },
}
ROUTING = """
Competition tool routing (takes precedence over upstream interface instructions):
Use ADK function calls to registered tools. Bash, bash, terminal and run_shell_command
map to run_command. Native read/read_file maps to read_file; native edits map to
edit_file or write_file. For file discovery and text search, call run_command with
bounded shell commands, for example find . -name '*.py' or grep -n 'pattern' path.py.
Choose function names only from the schemas in this request. Do not invent functions.
Keep planning notes in a temporary repository file when native planning tools are unavailable;
remove that file from the final diff.
Native textual action blocks do not execute: issue a function call instead.
Use get_status to review changes and submit_patch to finish; native echo/finish markers
alone do not submit. No web, interactive questions, package installation or external
models are available. Complete the issue with the available repository evidence.
All edits persist. Narrow command/file output to keep observations within 32k context.
Use repository-relative paths in shell commands; tools start in the repository root.
"""


def safe_placeholders(prompt: str) -> str:
    """Keep literal upstream identifiers from becoming undefined ADK state variables."""
    allowed = {
        "problem_description",
        "hints?",
        "selected_files",
        "selected_locations",
        "repair_summary",
    }
    return re.sub(
        r"\{+([A-Za-z_][A-Za-z_0-9?]*)\}+",
        lambda m: m[0] if m[1] in allowed else "<" + m[1] + ">",
        prompt,
    )


def shell_instruction(config: dict[str, Any], method: str) -> str:
    """Transfer the native policy while replacing its incompatible text-action protocol."""
    identity = config["agent"]["system_template"].split("Your response must", 1)[0].strip()
    template = config["agent"]["instance_template"]
    if method == "mini-swe-agent":
        intro, rest = template.split("## Recommended Workflow", 1)
        workflow, _ = rest.split("## Important Rules", 1)
        workflow = workflow.split("6. Submit", 1)[0]
        examples = template.split("## Useful command examples", 1)[1]
        examples = re.sub(r"\{%.*?%\}.*?\{%.*?endif.*?%\}", "", examples, flags=re.DOTALL)
        policy = intro + "\n## Recommended Workflow\n" + workflow
        policy += "\n## Useful command examples\n" + examples
    else:
        intro = template.split("For each response:", 1)[0]
        boundaries = template.split("## Important Boundaries", 1)[1].split(
            "## Command Execution Rules", 1
        )[0]
        environment = template.split("## Environment Details", 1)[1].split("## Submission", 1)[0]
        environment = environment.replace("- If a command isn't available, you can install it", "")
        policy = intro + "\n## Important Boundaries\n" + boundaries
        policy += "\n## Environment Details\n" + environment
    policy = policy.replace("issue ONE command", "issue one run_command function call")
    policy = policy.replace("mswea_bash_command", "bash")
    policy = policy.replace("{{task}}", "{problem_description}").replace("/testbed", "/workspace")
    interface = (
        "\nExecute exactly one shell action at a time by calling the run_command function. "
        "Command examples below show the argument of that function. "
        "Each command uses a new subshell; file edits persist. "
        "Call submit_patch when finished and verified.\n"
    )
    return safe_placeholders(identity + interface + policy) + "\n" + COMMON + ROUTING


def build_kaggle(root: Path, method: str, output: Path, *, budget_profile: str = "andrey") -> Path:
    if budget_profile not in EVALUATION_BUDGETS:
        raise ValueError("Unknown evaluation budget profile")
    if method not in METHODS:
        raise ValueError("Unknown Kaggle method")
    if method == "baseline":
        if budget_profile != "andrey":
            raise ValueError(
                "This baseline is the pinned Andrey sub1 package with its original budget"
            )
        source = root / ".runtime/diagnostics/cv2-migration/baseline"
        submission = output / "submission"
        shutil.copytree(source / "submission", submission)
        budgets = yaml.safe_load((submission / "eval_config.yaml").read_text())["evaluation"]
        if budgets != EVALUATION_BUDGETS["andrey"]:
            raise ValueError("Andrey baseline budgets changed")
        metadata = json.loads((source / "source.json").read_text())
        if metadata["files_sha256"] != tree_hashes(submission):
            raise ValueError("Andrey baseline differs from the pinned source")
        metadata.update(
            method=method,
            parent_exp="2026-10-06_001_no-lora-sample",
            reproduction_scope="Exact pinned Andrey sub1 solver package; common external317 evaluator and serving",
            candidate_sha256=tree_digest(submission),
            solver_files_sha256=tree_hashes(submission),
            sampling=yaml.safe_load((submission / "configs/sampling.yaml").read_text()),
            budget_profile=budget_profile,
            evaluation_budgets=budgets,
            compatibility_limitations=[
                "H200 batched research inference with virtual TP4 L4 timing; real L4 runtime is not certified"
            ],
        )
        write_json(output / "candidate_source.json", metadata)
        return submission
    parents = list((root / "experiments").glob("*_" + PARENTS[method] + "_*"))
    if len(parents) != 1:
        raise ValueError("Missing/ambiguous declared native parent")
    parent = parents[0]
    source = root / "data/harness_sources" / method
    if method in SOURCES:
        submission = build_candidate(
            root, method, parent=root / "experiments/2026-10-06_001_no-lora-sample", output=output
        )
    else:
        submission = output / "submission"
        (submission / "prompts").mkdir(parents=True, exist_ok=False)
        (submission / "configs").mkdir()
        captured = root / ".runtime/diagnostics/cv2-migration" / (method + "_system.md")
        provenance = captured.with_name(method + "_source.json")
        prompt = captured.read_text()
        (submission / "prompts/system.md").write_text(
            safe_placeholders(prompt) + "\n" + COMMON + ROUTING
        )
        (submission / "agent.yaml").write_text(
            agent(method.replace("-", "_") + "_kaggle", "prompts/system.md", BASIC_TOOLS)
        )
        shutil.copytree(
            parent / "config/submission/configs", submission / "configs", dirs_exist_ok=True
        ) if (parent / "config/submission/configs").is_dir() else None
        original = output / "upstream"
        original.mkdir()
        shutil.copy2(captured, original / "system.md")
        shutil.copy2(provenance, original / "capture.json")
        native_plan = json.loads((parent / "run.json").read_text())
        revision = native_plan["upstream"]["commit"]
        if method == "openhands":
            revision = native_plan["native_connector"]["openhands_sources"]["sdk"]
        write_json(
            output / "candidate_source.json",
            {
                "method": method,
                "source_url": "https://github.com/"
                + {
                    "openhands": "OpenHands/software-agent-sdk",
                    "opencode": "anomalyco/opencode",
                    "qwen-code": "QwenLM/qwen-code",
                }[method],
                "source_commit": revision,
                "native_prompt_capture": json.loads(provenance.read_text()),
                "compatibility_limitations": [
                    "Native CLI/SDK loop, tool scheduler and history processors replaced by official ADK",
                    "Original effective native system instruction frozen; native interfaces mapped to registered tools",
                    "Browser/network, CLI question/permission and native subagent mechanisms unavailable",
                    "OpenHands critic retries and Qwen native goal manager are not represented by this first declarative port",
                ],
                "parent_exp": parent.name,
            },
        )
    if method == "agentless":
        from gemma4_agent.harnesses.transfer import extract_definitions

        patch = (
            "\nfrom collections.abc import Callable\nfrom typing import Any\n"
            + extract_definitions(
                Path(__file__).parent / "native_agentless_structure.py",
                ["include_async_definitions", "definition"],
            )
            + "\nparse_python_file = include_async_definitions(parse_python_file)\n"
        )
        for script in (submission / "skills").glob("*/scripts/tools.py"):
            text = script.read_text()
            script.write_text(
                text.replace("if __name__ == '__main__':", patch + "\nif __name__ == '__main__':")
            )
    if method in {"mini-swe-agent", "live-swe-agent"}:
        config = yaml.safe_load((source / SOURCES[method]["files"][0]).read_text())
        (submission / "prompts/system.md").write_text(shell_instruction(config, method))
    elif method in SOURCES:
        for path in (submission / "prompts").glob("*.md"):
            text = safe_placeholders(path.read_text())
            routing = ROUTING
            if method == "agentless" and path.stem != "validate":
                text = text.replace(
                    "Before finishing, remove temporary reproduction/tool files from the repository diff,\n"
                    "inspect the final diff with get_status, and call submit_patch when this stage permits it.",
                    "Return this stage's requested report to the next stage after inspecting the evidence.",
                )
                if "submit_patch" in text:
                    raise ValueError("Non-final Agentless stage references the submission tool")
                routing = routing.replace(
                    "Use get_status to review changes and submit_patch to finish; native echo/finish markers\nalone do not submit.",
                    "Finish the current stage by returning its requested file list, locations or repair summary as text. "
                    "The sequential workflow then continues to the next stage. "
                    "Only the final validation stage finishes the entire task.",
                )
                if path.stem in {"files", "locations"}:
                    routing = routing.replace(
                        "Native read/read_file maps to read_file; native edits map to\nedit_file or write_file.",
                        "Native read/read_file maps to read_file. This stage only localizes code.",
                    )
                    text += (
                        "\nThis is a localization stage only. Inspect the repository and return "
                        "the requested paths or locations as a text report. Do not modify files "
                        "or implement the fix here; the repair stage handles edits.\n"
                    )
            path.write_text(text + "\n" + routing)
    # Native parents do not necessarily have a declarative solver package.
    sampling = {
        "temperature": 0.2,
        "top_p": 0.95,
        "max_output_tokens": 8192,
        "thinking_config": {"include_thoughts": True, "thinking_budget": 4096},
    }
    upstream_config = source / SOURCES[method]["files"][0] if method in SOURCES else None
    if upstream_config is not None and upstream_config.suffix == ".yaml":
        native = yaml.safe_load(upstream_config.read_text()).get("model", {})
        sampling["temperature"] = native.get("model_kwargs", {}).get(
            "temperature", sampling["temperature"]
        )
    (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling, sort_keys=False))
    budgets = EVALUATION_BUDGETS[budget_profile]
    (submission / "eval_config.yaml").write_text(
        yaml.safe_dump({"evaluation": budgets}, sort_keys=False)
    )
    capture = root / ".runtime/diagnostics/cv2-migration" / (method + "_source.json")
    if capture.is_file():
        observed = json.loads(capture.read_text())["sampling"]
        for key in ("temperature", "top_p", "top_k"):
            if observed.get(key) is not None:
                sampling[key] = observed[key]
        thinking = (observed.get("chat_template_kwargs") or {}).get("enable_thinking", True)
        sampling["thinking_config"] = {
            "include_thoughts": thinking,
            "thinking_budget": 4096 if thinking else 0,
        }
        (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling, sort_keys=False))
    for script in (submission / "skills").glob("*/scripts/*.py"):
        locator = (Path(__file__).parent / "assets/workspace_root.py").read_text()
        text = (
            locator
            + "\n"
            + script.read_text()
            .replace('default=Path("/workspace")', "default=_workspace_root()")
            .replace("cwd='/workspace'", "cwd=str(_workspace_root())")
            .replace(
                "result = subprocess.run(",
                "arguments = sys.argv[1:]\n"
                "if len(arguments) > 1:\n"
                "    arguments[1] = _workspace_argument(arguments[1])\n"
                "result = subprocess.run(",
            )
            .replace("*sys.argv[1:]", "*arguments")
            .replace(
                "path = (root / args.path).resolve()",
                "path = (root / Path(_workspace_argument(str(args.path)))).resolve()",
            )
        )
        script.write_text(text)
    if method == "agentless":
        for stage in (submission / "sub_agents").glob("*.yaml"):
            stage.write_text(stage.read_text() + "include_contents: none\n")
        for prompt in (submission / "prompts").glob("*.md"):
            text = prompt.read_text()
            for key in ("selected_files", "selected_locations", "repair_summary"):
                text = text.replace("{" + key + "}", "{" + key + "?}")
            prompt.write_text(
                text + "\nIf a previous stage report is empty, inspect the repository evidence "
                "and current diff to continue this stage. Always end this stage with a concise "
                "text report after your tool calls.\n"
            )
        for instruction in (submission / "skills").glob("*/SKILL.md"):
            text = instruction.read_text().replace(
                "The native parser reports synchronous functions/classes and their line intervals. It does not provide LibCST skeleton compression or complete async symbol coverage.",
                "The parser reports sync/async functions, classes and methods with their original line intervals. LibCST skeleton compression is not included.",
            )
            instruction.write_text(text)
    for prompt in (submission / "prompts").glob("*.md"):
        prompt.write_text(
            prompt.read_text().replace(
                "The working directory is /workspace. The shell is non-interactive and has no internet.",
                "Shell tools start in the repository root. Use repository-relative paths. "
                "The shell is non-interactive and has no internet.",
            )
        )
        if budget_profile == "andrey":
            priority = (
                "Complete this stage's localization report promptly and leave repair to the next stage. "
                if method == "agentless" and prompt.stem in {"files", "locations"}
                else "Prioritize an applied source fix over extended exploration. "
            )
            prompt.write_text(
                prompt.read_text()
                + "\nSession budget: 4.5 minutes of virtual L4 time, 45 counted tool calls, "
                "80 model turns. These are local experiment settings. "
                + priority
                + "Use get_status to check remaining "
                "budget. Verify and remove scratch files before submitting. After a successful "
                "submit_patch, finish with a brief text-only completion report; do not issue "
                "another tool call. A stage without submit_patch ends with its text report.\n"
            )
    metadata: dict[str, Any] = json.loads((output / "candidate_source.json").read_text())
    metadata.update(
        parent_exp=parent.name,
        schema_version="kaggle_candidate_v2",
        campaign="kaggle-external317-" + budget_profile,
        reproduction_scope="Declared Kaggle ADK port; no native-equivalence claim",
        candidate_sha256=tree_digest(submission),
        solver_files_sha256=tree_hashes(submission),
        sampling=sampling,
        budget_profile=budget_profile,
        evaluation_budgets=budgets,
        limits="Explicit experiment budgets in eval_config.yaml; inherited output/continuation defaults retained",
        sampling_and_budget="Observed native sampling when explicit; declared 8192 output allowance; explicit experiment budgets; one unseeded replicate",
        source_parent_quality="Complete native reference"
        if method in {"mini-swe-agent", "live-swe-agent"}
        else "Latest usable native reference; incomplete/invalid native runs do not establish a best score",
    )
    metadata["compatibility_limitations"] = [
        limitation
        for limitation in metadata["compatibility_limitations"]
        if not limitation.startswith(
            ("Native temperature zero", "Native unlimited steps/cost", "Native 250 steps")
        )
    ]
    metadata["compatibility_limitations"].append(
        "Skill scripts locate the sandbox workspace independently of their dispatch directory and map /workspace file arguments; Agentless AST indexing includes async definitions"
    )
    if method in {"mini-swe-agent", "live-swe-agent"}:
        metadata["compatibility_limitations"].append(
            "Native mandatory text action blocks and echo submission protocol replaced in the prompt by ADK function calls; upstream policy/workflow/tool-creation instructions retained"
        )
    if method == "agentless":
        metadata["compatibility_limitations"].append(
            "Independent stage contexts receive the issue and prior output keys through their instructions; localization and repair finish with textual state outputs; the submission tool is exposed only to final validation"
        )
    metadata["compatibility_limitations"].append(
        "Common official ADK compaction; output allowance 8192; observed parent thinking setting retained; no native context-policy hooks"
    )
    write_json(output / "candidate_source.json", metadata)
    return submission
