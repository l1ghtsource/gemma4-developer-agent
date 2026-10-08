import ast
import hashlib
import inspect
import io
import json
import re
import tokenize
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

AGENTLESS_CONTEXT_POLICY: dict[str, Any] = {
    "name": "agentless-context-v1",
    "context_tokens": 32768,
    "prompt_margin_tokens": 128,
    "repair_output_tokens": 4096,
    "reproduction_output_tokens": 2048,
    "skeleton_tokens": 7000,
    "localization_code_tokens": 24000,
    "long_string_chars": 256,
    "generation_policy": "Increase repair/reproducer output only; preserve upstream sampling, prompts, sample counts, parsing and reranking",
    "localization_policy": "Compact oversized skeleton literals, then signature annotations/defaults if needed; preserve identifiers. Shorten long literals in oversized fine-localization views without changing source line numbers",
}


def shortened_literal(value: str, limit: int) -> str:
    """Keep useful boundary text while removing long documentation or data payloads."""
    if len(value) <= limit:
        return value
    marker = " [long literal omitted in localization view] "
    remaining = max(0, limit - len(marker))
    head = (remaining + 1) // 2
    tail = remaining // 2
    return value[:head] + marker + (value[-tail:] if tail else "")


def compact_skeleton_source(code: str, limit: int, *, signatures_only: bool) -> str:
    """Modify only a disposable skeleton input; executable repository bytes stay intact."""

    class Compact(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.Constant:
            if isinstance(node.value, str):
                return ast.copy_location(ast.Constant(shortened_literal(node.value, limit)), node)
            return node

        def visit_arg(self, node: ast.arg) -> ast.arg:
            self.generic_visit(node)
            if signatures_only:
                node.annotation = None
            return node

        def visit_arguments(self, node: ast.arguments) -> ast.arguments:
            self.generic_visit(node)
            if signatures_only:
                node.defaults = [ast.Constant(Ellipsis) for _ in node.defaults]
                node.kw_defaults = [
                    ast.Constant(Ellipsis) if value is not None else None
                    for value in node.kw_defaults
                ]
            return node

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
            self.generic_visit(node)
            if signatures_only:
                node.returns = None
            return node

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
            self.generic_visit(node)
            if signatures_only:
                node.returns = None
            return node

        def visit_Assign(self, node: ast.Assign) -> ast.Assign:
            self.generic_visit(node)
            if signatures_only:
                node.value = ast.Constant(Ellipsis)
            return node

    tree = Compact().visit(ast.parse(code))
    return ast.unparse(ast.fix_missing_locations(tree))


def compact_localization_literals(code: str, limit: int) -> str:
    """Shorten literal values while retaining every original source line number."""
    lines = code.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    replacements = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError):
        return code
    for token in tokens:
        if token.type != tokenize.STRING:
            continue
        try:
            value = ast.literal_eval(token.string)
        except (ValueError, SyntaxError):
            continue
        if not isinstance(value, str) or len(value) <= limit:
            continue
        replacement = repr(shortened_literal(value, limit))
        replacement = replacement[:-1] + "\\\n" * token.string.count("\n") + replacement[-1]
        start = offsets[token.start[0] - 1] + token.start[1]
        end = offsets[token.end[0] - 1] + token.end[1]
        replacements.append((start, end, replacement))
    for start, end, replacement in reversed(replacements):
        code = code[:start] + replacement + code[end:]
    return code


def declaration_view(view: str, radius: int) -> str:
    """Keep original numbered declarations and nearby lines in an oversized localization view."""
    lines = view.splitlines()
    anchors = {
        index
        for index, line in enumerate(lines)
        if line.startswith("### ") or re.match(r"\d+\|\s*(?:async\s+def|def|class)\s+", line)
    }
    selected = set(range(min(12, len(lines))))
    selected.update(range(max(0, len(lines) - 12), len(lines)))
    for index in anchors:
        selected.update(range(max(0, index - radius), min(len(lines), index + radius + 1)))
    result: list[str] = []
    previous = -1
    for index in sorted(selected):
        if index != previous + 1:
            result.append("... [localization body omitted; original line numbers retained] ...")
        line = lines[index]
        result.append(line if len(line) <= 512 else line[:512] + " [line tail omitted]")
        previous = index
    return "\n".join(result)


class AgentlessContext:
    """Adapt declared generation/localization views around the original native stages."""

    def __init__(self, request: dict[str, Any], output: Path, api: Any) -> None:
        from gemma4_agent.harnesses.native_agentless_structure import AGENTLESS_STRUCTURE_POLICY

        policy = request.get("agentless_context_policy")
        if policy not in (AGENTLESS_CONTEXT_POLICY, AGENTLESS_STRUCTURE_POLICY):
            raise ValueError("Unknown frozen Agentless context policy")
        self.policy = policy
        self.output = output
        self.api = api
        self.model = request["model_name"].removeprefix("openai/")
        self.endpoint = request["api_base"].removesuffix("/v1").rstrip("/") + "/tokenize"
        self.client = httpx.Client(timeout=60, trust_env=False)
        self.counts: dict[str, int] = {}
        self.stats: dict[str, Any] = {
            "queries": 0,
            "max_prompt_tokens": 0,
            "max_reserved_context_tokens": 0,
            "compacted_skeletons": 0,
            "compacted_localization_views": 0,
            "finish_reasons": {},
        }

    def count(self, message: str | list[dict[str, Any]], model: str | None = None) -> int:
        """Count the original system/user messages with the actual Gemma chat template."""
        config = self.api.create_chatgpt_config(message, max_tokens=1, model=self.model)
        return self.count_messages(config["messages"])

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        key = json.dumps(messages, sort_keys=True)
        if key not in self.counts:
            response = self.client.post(
                self.endpoint,
                json={"model": self.model, "messages": messages, "add_generation_prompt": True},
            )
            response.raise_for_status()
            self.counts[key] = int(response.json()["count"])
        return self.counts[key]

    def prepare(self, config: dict[str, Any], stage: str) -> dict[str, Any]:
        """Preserve the native request except for the declared stage output allowance."""
        prepared = dict(config)
        if stage == "agentless.repair.repair":
            prepared["max_tokens"] = self.policy["repair_output_tokens"]
        elif stage == "agentless.test.generate_reproduction_tests":
            prepared["max_tokens"] = self.policy["reproduction_output_tokens"]
        elif stage == "agentless.fl.localize" and "localization_output_tokens" in self.policy:
            prepared["max_tokens"] = self.policy["localization_output_tokens"]
        count = self.count_messages(prepared["messages"])
        reserved = count + prepared["max_tokens"] + self.policy["prompt_margin_tokens"]
        if reserved > self.policy["context_tokens"]:
            raise ValueError(
                f"Agentless {stage} needs {reserved} reserved context tokens; "
                "refusing to truncate the issue or editable repair context"
            )
        self.stats["queries"] += 1
        self.stats["max_prompt_tokens"] = max(self.stats["max_prompt_tokens"], count)
        self.stats["max_reserved_context_tokens"] = max(
            self.stats["max_reserved_context_tokens"], reserved
        )
        with (self.output / "context_events.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "query": self.stats["queries"],
                        "stage": stage,
                        "prompt_tokens": count,
                        "native_output_tokens": config["max_tokens"],
                        "output_tokens": prepared["max_tokens"],
                        "samples": prepared.get("n", 1),
                        "request_sha256": hashlib.sha256(
                            json.dumps(prepared, sort_keys=True).encode()
                        ).hexdigest(),
                        "reserved_context_tokens": reserved,
                    }
                )
                + "\n"
            )
        return prepared

    def observe_response(self, response: Any) -> None:
        with (self.output / "model_responses.jsonl").open("a") as stream:
            stream.write(json.dumps(response.model_dump(mode="json")) + "\n")
        for choice in response.choices:
            reason = choice.finish_reason
            finishes = self.stats["finish_reasons"]
            finishes[reason] = finishes.get(reason, 0) + 1

    def install_localization(self, fl: Any, select: Any) -> None:
        """Keep native localization stages and parsers; replace oversized code views."""
        self.api.num_tokens_from_messages = self.count
        select.num_tokens_from_messages = self.count
        fl.MAX_CONTEXT_LENGTH = 32768 - 2048 - self.policy["prompt_margin_tokens"]
        select.MAX_CONTEXT_LENGTH = 32768 - 1024 - self.policy["prompt_margin_tokens"]
        original_skeleton: Callable[..., str] = fl.get_skeleton
        original_context = fl.construct_topn_file_context

        def skeleton(code: str, *args: Any, **kwargs: Any) -> str:
            view = original_skeleton(code, *args, **kwargs)
            before = self.count(view)
            if before <= self.policy["skeleton_tokens"]:
                return view
            for signatures_only in (False, True):
                compact = compact_skeleton_source(
                    code, self.policy["long_string_chars"], signatures_only=signatures_only
                )
                view = original_skeleton(compact, *args, **kwargs)
                if self.count(view) <= self.policy["skeleton_tokens"]:
                    self.stats["compacted_skeletons"] += 1
                    return view
            raise ValueError("Agentless skeleton identifiers exceed the declared file view budget")

        def context(*args: Any, **kwargs: Any) -> Any:
            result = original_context(*args, **kwargs)
            if self.count(result[0]) <= self.policy["localization_code_tokens"]:
                return result
            bound = inspect.signature(original_context).bind(*args, **kwargs)
            bound.arguments["file_contents"] = {
                name: compact_localization_literals(code, self.policy["long_string_chars"])
                for name, code in bound.arguments["file_contents"].items()
            }
            result = original_context(*bound.args, **bound.kwargs)
            self.stats["compacted_localization_views"] += 1
            if self.policy["name"] == "agentless-structure-v2":
                for radius in (6, 2, 0):
                    if self.count(result[0]) <= self.policy["localization_code_tokens"]:
                        break
                    result = (declaration_view(result[0], radius), result[1])
            return result

        fl.get_skeleton = skeleton
        fl.construct_topn_file_context = context
