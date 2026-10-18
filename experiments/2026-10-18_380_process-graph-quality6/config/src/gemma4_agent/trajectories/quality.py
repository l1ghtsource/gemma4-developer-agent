import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median
from typing import Any

from unidiff import PatchSet

from gemma4_agent.trajectories.budgets import apply_gemma_template
from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.verifier import read_patch


def encoding_errors(record: dict[str, Any]) -> list[str]:
    """Check pretokenized causal targets without silently regenerating labels."""
    encoding = record["encoding"]
    identifiers = encoding["input_ids"]
    labels = encoding["labels"]
    mask = encoding["loss_mask"]
    errors = []
    if len(identifiers) != len(labels) or len(labels) != len(mask):
        return ["encoding_length_mismatch"]
    if any(type(value) is not int or value < 0 for value in identifiers):
        errors.append("invalid_token_id")
    if any(value not in (0, 1) for value in mask):
        errors.append("nonbinary_loss_mask")
    if labels != [
        token if selected else -100 for token, selected in zip(identifiers, mask, strict=True)
    ]:
        errors.append("labels_do_not_match_mask")
    if sum(mask) != encoding["assistant_target_tokens"] or not sum(mask):
        errors.append("target_count_mismatch")
    if mask and mask[0]:
        errors.append("unpredictable_first_token_target")
    return errors


def observation_mask_errors(record: dict[str, Any], tokenizer: Any) -> list[str]:
    """Locate literal observation bodies independently of assistant prefix spans."""
    text = apply_gemma_template(
        tokenizer,
        record["messages"],
        tools=record["tools"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
    )
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    errors = []
    if list(encoded["input_ids"]) != record["encoding"]["input_ids"]:
        return ["current_tokenizer_does_not_reproduce_frozen_ids"]
    cursor = 0
    for message in record["messages"]:
        if message["role"] != "tool":
            continue
        body = message["content"]
        start = text.find(body, cursor)
        if start < 0:
            errors.append("observation_not_literal_in_render:" + message["tool_call_id"])
            continue
        end = start + len(body)
        cursor = end
        for index, (left, right) in enumerate(encoded["offset_mapping"]):
            if left < end and right > start and record["encoding"]["loss_mask"][index]:
                errors.append("observation_has_training_loss:" + message["tool_call_id"])
                break
    return errors


def reasoning_mask_errors(
    record: dict[str, Any], tokenizer: Any, *, require_each_action: bool = True
) -> list[str]:
    """Audit actual reasoning loss, retaining the legacy per-action requirement by default."""
    from gemma4_agent.trajectories.budgets import gemma_messages

    messages = gemma_messages(record["messages"])
    text = apply_gemma_template(
        tokenizer,
        messages,
        tools=record["tools"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
    )
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(encoded["input_ids"]) != record["encoding"]["input_ids"]:
        return ["reasoning_encoding_mismatch"]
    errors = []
    for index, message in enumerate(messages):
        if not message.get("tool_calls") and (
            require_each_action or not message.get("reasoning_content")
        ):
            continue
        reasoning = message.get("reasoning_content", "")
        if not isinstance(reasoning, str) or (require_each_action and len(reasoning.strip()) < 40):
            errors.append("missing_nontrivial_reasoning:" + str(index))
            continue
        if not reasoning:
            continue
        prefix = apply_gemma_template(
            tokenizer,
            messages[:index],
            tools=record["tools"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        completion = apply_gemma_template(
            tokenizer,
            messages[: index + 1],
            tools=record["tools"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=True,
        )
        start = text.find(reasoning, len(prefix), len(completion))
        if start < 0:
            errors.append("reasoning_not_serialized:" + str(index))
            continue
        positions = [
            i
            for i, (left, right) in enumerate(encoded["offset_mapping"])
            if start <= left < right <= start + len(reasoning)
        ]
        if not positions or any(record["encoding"]["loss_mask"][i] != 1 for i in positions):
            errors.append("reasoning_not_loss_target:" + str(index))
    return errors


def trace_features(record: dict[str, Any], task: dict[str, Any], patch: str) -> dict[str, Any]:
    """Describe all replay turns; signals request human review, not automatic rejection."""
    messages = record["messages"]
    tools: Counter[str] = Counter()
    commands = []
    actions = []
    observations = []
    first_edit = None
    for message in messages:
        if message["role"] == "assistant":
            for call in message.get("tool_calls", []):
                function = call["function"]
                name, arguments = function["name"], function["arguments"]
                tools[name] += 1
                actions.append(
                    {
                        "tool": name,
                        "arguments": arguments,
                        "intention": message.get("reasoning_content", ""),
                    }
                )
                if name in {"edit_file", "write_file"} and first_edit is None:
                    first_edit = len(actions) - 1
                if name == "run_command":
                    commands.append(arguments["command"])
        elif message["role"] == "tool":
            observations.append({"name": message["name"], "result": json.loads(message["content"])})
    changes = PatchSet(patch)
    added = [line.value for file in changes for hunk in file for line in hunk if line.is_added]
    removed = [line.value for file in changes for hunk in file for line in hunk if line.is_removed]
    issue = task["problem_statement"]
    rationale = "\n".join(action["intention"] for action in actions)
    finals = [
        m.get("content", "")
        for m in messages
        if m["role"] == "assistant" and not m.get("tool_calls")
    ]
    return {
        "instance_id": record["instance_id"],
        "repo": record["repo"],
        "issue": issue,
        "issue_words": len(issue.split()),
        "license_spdx": record["license_spdx"],
        "tools": dict(tools),
        "commands": commands,
        "actions": actions,
        "observations": observations,
        "final": finals,
        "has_behavior_check": any(command.strip() != "git diff --check" for command in commands),
        "has_search": any(re.search(r"\b(?:grep|rg|find)\b", command) for command in commands),
        "reads_before_first_edit": first_edit,
        "truncated_reads": sum(
            bool(o["result"].get("is_truncated")) for o in observations if o["name"] == "read_file"
        ),
        "tool_error_results": [
            o for o in observations if o["result"].get("status") not in (None, "ok", "success")
        ],
        "privileged_wording_signal": bool(
            re.search(
                r"reference patch|gold solution|hidden tests|provided patch",
                rationale + "\n".join(finals),
                re.I,
            )
        ),
        "test_pass_claim_signal": bool(
            re.search(
                r"tests? (?:have )?passed|all tests pass|test suite passes",
                rationale + "\n".join(finals),
                re.I,
            )
        ),
        "patch_files": [file.path for file in changes],
        "patch_hunks": sum(len(file) for file in changes),
        "added_lines": len(added),
        "removed_lines": len(removed),
        "comment_only_added_lines": sum(line.lstrip().startswith("#") for line in added),
        "patch": patch,
        "budget": record["budget"],
        "encoding_errors": encoding_errors(record),
        "target_tokens": record["encoding"]["assistant_target_tokens"],
        "target_fraction": record["encoding"]["assistant_target_tokens"]
        / len(record["encoding"]["input_ids"]),
    }


def quality_review(root: Path, output: Path, *, tokenizer: Any = None) -> dict[str, Any]:
    """Write a read-only census and complete human-review bundle beside diagnostics."""
    if output.exists():
        raise ValueError("Use a fresh output directory; preserve earlier audit evidence")
    output.mkdir(parents=True)
    dataset = root / "sft-audited.jsonl"
    manifest = json.loads((root / "manifest.json").read_text())
    tasks = {
        row["instance_id"]: row
        for row in map(json.loads, (root / "tasks.jsonl").read_text().splitlines())
    }
    records = [json.loads(line) for line in dataset.read_text().splitlines()]
    reviews = []
    for record in records:
        iid = record["instance_id"]
        directory = (
            root
            / "artifacts"
            / iid
            / f"teacher-{record['teacher_attempt']}"
            / f"compressed-{record['compression_attempt']}"
        )
        review = trace_features(record, tasks[iid], read_patch(directory / "patch.diff"))
        evidence = Path(manifest["bindings"][iid]["evidence"])
        candidate = json.loads((evidence / "candidate.json").read_text())
        verification = json.loads((evidence / "verification.json").read_text())
        sources = json.loads((evidence / "issue_sources.json").read_text())
        review.update(
            source_provenance=candidate["provenance"],
            issue_edited_after_fix=any(
                source.get("lastEditedAt") and source["lastEditedAt"] > candidate["first_fix_at"]
                for source in sources
            ),
            issue_created_after_fix=any(
                source["createdAt"] > candidate["first_fix_at"] for source in sources
            ),
            required_f2p_count=len(verification["required_f2p"]),
            required_p2p_count=len(verification["required_p2p"]),
            production_paths=candidate["production_paths"],
            withheld_test_path_actions=[
                a
                for a in review["actions"]
                if a["arguments"].get("filepath") in candidate["test_paths"]
            ],
            attempt=record["compression_attempt"],
            tokenizer_observation_errors=observation_mask_errors(record, tokenizer)
            if tokenizer is not None
            else None,
        )
        reviews.append(review)
    exact_duplicates = []
    near_issues = []
    for index, left in enumerate(reviews):
        normalized = " ".join(left["issue"].lower().split())
        for right in reviews[index + 1 :]:
            other = " ".join(right["issue"].lower().split())
            if left["patch"] == right["patch"]:
                exact_duplicates.append([left["instance_id"], right["instance_id"]])
            ratio = SequenceMatcher(None, normalized, other, autojunk=False).ratio()
            if ratio >= 0.8:
                near_issues.append(
                    {"ids": [left["instance_id"], right["instance_id"]], "similarity": ratio}
                )
    outcomes = [json.loads((root / "artifacts" / iid / "result.json").read_text()) for iid in tasks]
    aggregate = {
        "schema": "teacher_trace_quality_census_v1",
        "dataset_sha256": digest(dataset),
        "cohort_sha256": digest(root / "manifest.json"),
        "planned": len(tasks),
        "accepted": len(records),
        "rejected": [row for row in outcomes if not row["accepted"]],
        "unique_repos": len({row["repo"] for row in records}),
        "licenses": dict(Counter(row["license_spdx"] for row in reviews)),
        "tool_totals": dict(sum((Counter(row["tools"]) for row in reviews), Counter())),
        "behavior_checks": sum(row["has_behavior_check"] for row in reviews),
        "search_traces": sum(row["has_search"] for row in reviews),
        "truncated_read_traces": sum(row["truncated_reads"] > 0 for row in reviews),
        "error_result_traces": sum(bool(row["tool_error_results"]) for row in reviews),
        "issue_edited_after_fix": [
            row["instance_id"] for row in reviews if row["issue_edited_after_fix"]
        ],
        "issue_created_after_fix": [
            row["instance_id"] for row in reviews if row["issue_created_after_fix"]
        ],
        "encoding_errors": {
            row["instance_id"]: row["encoding_errors"] for row in reviews if row["encoding_errors"]
        },
        "observation_mask_errors": {
            row["instance_id"]: row["tokenizer_observation_errors"]
            for row in reviews
            if row["tokenizer_observation_errors"]
        },
        "withheld_path_actions": [
            row["instance_id"] for row in reviews if row["withheld_test_path_actions"]
        ],
        "wording_signals": [
            row["instance_id"]
            for row in reviews
            if row["privileged_wording_signal"] or row["test_pass_claim_signal"]
        ],
        "exact_patch_duplicates": exact_duplicates,
        "similar_issues": near_issues,
        "target_tokens_total": sum(row["target_tokens"] for row in reviews),
        "target_fraction_median": median(row["target_fraction"] for row in reviews),
        "scope": "Read-only census and review signals; not an automatic semantic or training approval",
    }
    write_json(output / "census.json", aggregate)
    (output / "review.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reviews)
    )
    return aggregate
