import ast
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

from gemma4_agent.harnesses.transfer import transfer_agentless, transfer_swe_editor
from scripts.runtime.research_state import tree_digest, write_json
from scripts.runtime.runtime_tools import sha256

MODEL = "gemma-4-31b-it-qat-w4a16-ct"
BASIC_TOOLS = ["run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch"]
READ_TOOLS = ["run_command", "read_file", "get_status"]
CAMPAIGN = "public-harness-v1"
SOURCES = {
    "official-policy-no-lora": {
        "url": "https://www.kaggle.com/competitions/gemma-4-developer-agent/data",
        "files": [
            "agent.yaml",
            "sub_agents/code_analyzer.yaml",
            "prompts/system.md",
            "prompts/analyzer.md",
            "configs/sampling.yaml",
            "eval_config.yaml",
        ],
        "mechanism": "Official sample root and analyzer policy with its nine SDK tools",
        "limitations": [
            "Both sample LoRA declarations removed; this is not the unmodified official sample",
            "Parent sampling and operational budgets replace the downloaded sample settings",
            "Original prompts retained, including their documented retrieval and short-turn assumptions",
            "Source pinned by selected file content hashes; the downloaded kit has no Git revision",
        ],
    },
    "live-swe-agent": {
        "url": "https://github.com/OpenAutoCoder/live-swe-agent",
        "files": ["config/livesweagent_swebench.yaml", "LICENSE"],
        "mechanism": "Shell repair loop with task-specific Python tool creation and repeated adaptation",
        "limitations": [
            "Native text parser and post-action template replaced by ADK function calling and persistent instructions",
            "Native 250 steps and dollar budget replaced by the common operational budget",
            "Native temperature zero replaced by parent sampling for this system comparison",
            "Offline sandbox cannot install arbitrary dependencies; generated helpers use available packages",
        ],
    },
    "mini-swe-agent": {
        "url": "https://github.com/SWE-agent/mini-swe-agent",
        "files": ["src/minisweagent/config/default.yaml", "LICENSE.md"],
        "mechanism": "Single shell action, reproduction, edit, edge-case verification",
        "limitations": [
            "Native text action parser and error retries replaced by official ADK function calling",
            "SDK output caps, continuation and compaction replace the native observation/history policy",
            "Native unlimited steps/cost replaced by the common comparison budget",
        ],
    },
    "swe-agent": {
        "url": "https://github.com/SWE-agent/SWE-agent",
        "files": ["config/default.yaml", "LICENSE"],
        "mechanism": "Current default repair workflow, bounded file navigation/editing, submit review",
        "limitations": [
            "Native registry/filemap, Anthropic edit and review tools mapped to SDK tools and instructions",
            "Review is instruction-driven; the native mandatory review-on-submit hook is not reproduced",
            "Native history processors and tool error messages replaced by the scoring SDK",
        ],
    },
    "agentless": {
        "url": "https://github.com/OpenAutoCoder/Agentless",
        "files": ["agentless/fl/FL.py", "agentless/repair/repair.py", "LICENSE"],
        "mechanism": "Hierarchical file/location localization, repair, visible-test validation in four ADK stages",
        "limitations": [
            "Source-inspired staged ADK port, not native non-agentic Agentless reproduction",
            "Source skeleton/context builder replaced by bounded sandbox inspection",
            "Single repair under the common budget; native multiple-patch sampling and reranking omitted",
            "Native regression/reproduction test generation and filtering not reproduced",
        ],
    },
}
COMMON = """You are solving a repository issue in the official competition sandbox.
The working directory is /workspace. The shell is non-interactive and has no internet.
Use registered tools through function calls. Text code blocks do not execute commands.
Inspect tool responses and correct failed commands or edits before continuing.
Keep command output bounded by narrowing paths, patterns and line ranges.
The evaluator's private tests and reference patch are unavailable; use visible evidence.
Do not fabricate a passing test result. Preserve source edits when a visible test cannot run.
Before finishing, remove temporary reproduction/tool files from the repository diff,
inspect the final diff with get_status, and call submit_patch when this stage permits it.

Issue:
{problem_description}

Hints:
{hints?}
"""


def python_string(path: Path, name: str, *, class_name: str | None = None) -> str:
    """Read a literal upstream prompt without importing downloaded Python."""
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if class_name:
        nodes = next(
            node.body
            for node in nodes
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
    for node in nodes:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise ValueError(f"Missing literal upstream prompt: {name}")


def agent(
    name: str,
    prompt: str,
    tools: list[str],
    *,
    output_key: str | None = None,
    include_prefix: str = "",
    skills: list[str] | None = None,
) -> str:
    values: dict[str, Any] = {"name": name, "model": MODEL}
    if output_key:
        values["output_key"] = output_key
    result = yaml.safe_dump(values, sort_keys=False)
    result += f"instruction: !include {include_prefix}{prompt}\n"
    result += yaml.safe_dump({"tools": tools}, sort_keys=False)
    if skills:
        result += yaml.safe_dump({"skills": skills}, sort_keys=False)
    return result + f"generate_content_config: !include {include_prefix}configs/sampling.yaml\n"


def build_candidate(
    root: Path, method: str, *, parent: Path, output: Path, native_tools: bool = True
) -> Path:
    """Freeze an upstream policy port and its provenance outside the solver package."""
    spec = SOURCES[method]
    source = (
        root / "data/sample_submission"
        if method == "official-policy-no-lora"
        else root / "data/harness_sources" / method
    )
    commit = None
    if method != "official-policy-no-lora":
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source, text=True
        ).strip()
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=source, text=True).strip():
            raise ValueError("Upstream checkout must be clean")
    if output.exists():
        raise FileExistsError(output)
    submission = output / "submission"
    (submission / "prompts").mkdir(parents=True)
    (submission / "configs").mkdir()
    for relative in ("configs/sampling.yaml", "eval_config.yaml"):
        shutil.copyfile(parent / "config/submission" / relative, submission / relative)
    upstream = output / "upstream"
    files = {}
    for relative in spec["files"]:
        target = upstream / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
        files[relative] = sha256(target)
    shutil.copyfile(Path(__file__), upstream / "policy_port_builder.py")
    transferred = {}
    if native_tools and method == "swe-agent":
        transferred = transfer_swe_editor(source, submission, BASIC_TOOLS)
    elif native_tools and method == "agentless":
        transferred = transfer_agentless(source, submission, BASIC_TOOLS)
    for relative in transferred:
        original = (
            Path(__file__).parent / relative.removeprefix("adapter/")
            if relative.startswith("adapter/")
            else source / relative
        )
        if original.is_file():
            target = upstream / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
    if method == "official-policy-no-lora":
        for relative in spec["files"]:
            if relative in {"configs/sampling.yaml", "eval_config.yaml"}:
                continue
            target = submission / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            text = (source / relative).read_text()
            if relative.endswith(".yaml"):
                text, count = re.subn(r"(?m)^adapter: [^\n]+\n", "", text)
                if count != 1:
                    raise ValueError("Expected one adapter declaration in each official agent")
            target.write_text(text)
    elif method == "live-swe-agent":
        config = yaml.safe_load((source / spec["files"][0]).read_text())
        template = config["agent"]["instance_template"]
        workflow = template.split("## Recommended Workflow\n", 1)[1].split(
            "## Command Execution Rules", 1
        )[0]
        tool_creation = template.split("**IMPORTANT TOOL CREATION INSTRUCTIONS**", 1)[1].split(
            "### Example of creating a custom tool:", 1
        )[0]
        prompt = (
            COMMON
            + "\nRecommended workflow:\n"
            + workflow
            + "\n"
            + tool_creation
            + "\nExecute one shell action at a time with run_command. After each observation, "
            "reflect on whether a task-specific helper would improve the next action. "
            "Create helpers under /tmp and invoke them with Python so they stay out of the patch. "
            "Make at least a simple edit helper as directed by the upstream policy. "
            "Use only installed packages; internet access is unavailable.\n"
        )
        (submission / "prompts/system.md").write_text(prompt)
        (submission / "agent.yaml").write_text(
            agent(
                "live_swe_adk", "prompts/system.md", ["run_command", "get_status", "submit_patch"]
            )
        )
    elif method == "mini-swe-agent":
        config = yaml.safe_load((source / spec["files"][0]).read_text())
        workflow = config["agent"]["instance_template"].split("## Recommended Workflow\n", 1)[1]
        workflow = workflow.split("## Important Rules", 1)[0].strip()
        workflow = workflow.split("6. Submit", 1)[0].rstrip()
        prompt = (
            COMMON
            + "\n"
            + workflow
            + "\nExecute exactly one shell action at a time with run_command.\n"
        )
        (submission / "prompts/system.md").write_text(prompt)
        (submission / "agent.yaml").write_text(
            agent(
                "mini_swe_adk", "prompts/system.md", ["run_command", "get_status", "submit_patch"]
            )
        )
    elif method == "swe-agent":
        config = yaml.safe_load((source / spec["files"][0]).read_text())
        template = config["agent"]["templates"]["instance_template"]
        workflow = template.split("Follow these steps to resolve the issue:", 1)[1]
        review = config["agent"]["tools"]["registry_variables"]["SUBMIT_REVIEW_MESSAGES"][0]
        review = review.split("Here is a list of all of your changes:", 1)[0]
        review = review.replace(
            "Run the submit command again to confirm.", "Inspect get_status and call submit_patch."
        )
        prompt = (
            COMMON
            + "\nFollow these steps to resolve the issue:"
            + workflow
            + "\nBefore submission:\n"
            + review
        )
        prompt += (
            "\nUse read_file for bounded numbered views and edit_file for exact replacements.\n"
        )
        if native_tools:
            prompt += (
                "\nFirst load_skill swe-editor. Use its transferred native view, str_replace, insert, "
                "create and undo_edit commands through run_skill_script for file operations. "
                "Use run_command for shell and tests. SDK file tools remain fallbacks.\n"
            )
        (submission / "prompts/system.md").write_text(prompt)
        (submission / "agent.yaml").write_text(
            agent(
                "swe_agent_adk",
                "prompts/system.md",
                BASIC_TOOLS,
                skills=["skills/swe-editor"] if native_tools else None,
            )
        )
    else:
        (submission / "sub_agents").mkdir()
        fl = source / "agentless/fl/FL.py"
        files_prompt = python_string(fl, "obtain_relevant_files_prompt", class_name="LLMFL")
        files_prompt = files_prompt.replace("{problem_statement}", "{problem_description}")
        files_prompt = files_prompt.replace(
            "{structure}", "Inspect the repository structure with run_command."
        )
        locations = python_string(
            fl, "obtain_relevant_code_combine_top_n_prompt", class_name="LLMFL"
        )
        locations = locations.replace("{problem_statement}", "{problem_description}")
        locations = locations.replace(
            "{file_contents}", "Read the files selected in {selected_files} with read_file."
        )
        repair = python_string(
            source / "agentless/repair/repair.py", "repair_prompt_combine_topn_cot_str_replace"
        )
        repair = repair.replace("{problem_statement}", "{problem_description}")
        repair = repair.replace(
            "{repair_relevant_file_instruction}", "Inspect the selected files and locations below."
        )
        repair = repair.replace(
            "{content}",
            "Selected files:\n{selected_files}\nSelected locations:\n{selected_locations}",
        )
        stages = [
            (
                "files",
                COMMON
                + files_prompt
                + "\nDo not edit files or submit. Return the file list to the next stage.\n",
                READ_TOOLS,
                "selected_files",
            ),
            (
                "locations",
                COMMON
                + locations
                + "\nDo not edit files or submit. Return the locations to the next stage.\n",
                READ_TOOLS,
                "selected_locations",
            ),
            (
                "repair",
                COMMON
                + repair
                + "\nRead the current code and make one minimal, general repair using the registered edit_file or write_file function. Do not submit; return a concise patch description for validation.\n",
                BASIC_TOOLS[:-1],
                "repair_summary",
            ),
            (
                "validate",
                COMMON
                + "\nRepair summary:\n{repair_summary}\nRun the smallest visible reproduction and relevant tests. Inspect the diff. Correct a demonstrated defect if necessary, then submit_patch. Do not use evaluator-only tests or labels.\n",
                BASIC_TOOLS,
                None,
            ),
        ]
        for name, prompt, tools, output_key in stages:
            skill_name = "agentless-read" if name in {"files", "locations"} else "agentless-tools"
            if native_tools:
                prompt += (
                    f"\nFirst load_skill {skill_name}. Use its transferred Agentless helpers through "
                    "run_skill_script: tree for repository localization, outline and numbered context "
                    "for location inspection, and apply for repair when this stage permits edits. "
                    "Use run_command for visible tests.\n"
                )
            (submission / f"prompts/{name}.md").write_text(prompt)
            (submission / f"sub_agents/{name}.yaml").write_text(
                agent(
                    "agentless_" + name,
                    f"prompts/{name}.md",
                    tools,
                    output_key=output_key,
                    include_prefix="../",
                    skills=["skills/" + skill_name] if native_tools else None,
                )
            )
        (submission / "agent.yaml").write_text(
            yaml.safe_dump(
                {
                    "agent_class": "SequentialAgent",
                    "name": "agentless_staged_adk",
                    "sub_agents": [
                        {"config_path": f"sub_agents/{name}.yaml"} for name, *_ in stages
                    ],
                },
                sort_keys=False,
            )
        )
    manifest = {
        "schema_version": "public_harness_candidate_v1",
        "campaign": CAMPAIGN,
        "method": method,
        "source_url": spec["url"],
        "source_commit": commit,
        "source_pin": commit or tree_digest(upstream),
        "source_files_sha256": files,
        "transferred_tool_files_sha256": transferred,
        "mechanism": spec["mechanism"],
        "reproduction_scope": "Source-pinned ADK policy port under common Gemma inference budgets",
        "compatibility_limitations": spec["limitations"],
        "parent_exp": parent.name,
        "parent_candidate_sha256": tree_digest(parent / "config/submission"),
        "candidate_sha256": tree_digest(submission),
        "sampling_and_budget": "Byte-identical parent sampling/eval config; one unseeded replicate",
        "model_context": 32768,
        "l4_replay_gate": "pending",
    }
    if transferred:
        manifest["mechanism"] += "; transferred native deterministic tools in sandbox skills"
        manifest["compatibility_limitations"] = [
            value
            for value in spec["limitations"]
            if not value.startswith("Native registry/filemap")
        ] + (
            [
                "Native editor/registry preserved; tree-sitter filemap uses the native fallback because its binary dependencies are absent",
                "Pinned native undo_edit does not persist history across CLI calls; rollback requires preserving old content",
                "Skill activation and script-dispatch overhead are included in measured inference time",
            ]
            if method == "swe-agent"
            else [
                "Native AST structure/context/patch parsing/syntax functions transferred; LibCST skeleton and global-variable resolver are not included",
                "Readonly stages expose scripts that reject editing operations",
            ]
        )
    write_json(output / "candidate_source.json", manifest, exclusive=True)
    return submission


def registration(candidate: Path) -> dict[str, Any]:
    source = json.loads((candidate.parent / "candidate_source.json").read_text())
    return {
        "parent_exp": source["parent_exp"],
        "campaign": source["campaign"],
        "method": source,
        "hypothesis": f"Measure complete dev resolution and cost of {source['method']} policy under supported ADK",
        "single_change": source["mechanism"]
        + "; bundled prompt/tool/workflow changes documented in candidate_source.json",
        "selection_rule": "Complete all 75 dev observations; report descriptive system metrics without paired RNG or native-harness parity claims",
        "search_budget": None,
        "completion_decision": "inconclusive",
    }
