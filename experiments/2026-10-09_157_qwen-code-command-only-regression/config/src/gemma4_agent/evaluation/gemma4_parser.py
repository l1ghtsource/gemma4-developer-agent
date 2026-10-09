import ast
import hashlib
import json
from pathlib import Path
from typing import Any

LEGACY_SHA256 = "682b2152b76c031df9c58c3ffbb5b243945be5d8957ebdce00faef1b9de6b889"
UPSTREAM = "https://github.com/vllm-project/vllm/blob/main/vllm/parser/gemma4.py"


def patch_parser(source: str) -> str:
    """Backport cursor progress guards and delimiter-aware nested array scanning."""
    edits = {
        "            result[key] = _parse_gemma4_value(args_str[val_start:i])": (
            "            if i == val_start:\n"
            "                logger.warning('Gemma4 object parser made no progress at %d', i)\n"
            "                break\n"
            "            result[key] = _parse_gemma4_value(args_str[val_start:i])"
        ),
        "            items.append(_parse_gemma4_value(arr_str[val_start:i]))": (
            "            if i == val_start:\n"
            "                logger.warning('Gemma4 array parser made no progress at %d', i)\n"
            "                break\n"
            "            items.append(_parse_gemma4_value(arr_str[val_start:i]))"
        ),
        '            while i < n and depth > 0:\n                if arr_str[i] == "[":': (
            "            while i < n and depth > 0:\n"
            "                if arr_str[i:].startswith(STRING_DELIM):\n"
            "                    i += len(STRING_DELIM)\n"
            "                    nd = arr_str.find(STRING_DELIM, i)\n"
            "                    i = nd + len(STRING_DELIM) if nd != -1 else n\n"
            "                    continue\n"
            '                if arr_str[i] == "[":'
        ),
    }
    for old, new in edits.items():
        if source.count(old) != 1:
            raise ValueError("Unexpected pinned Gemma4 parser implementation")
        source = source.replace(old, new)
    ast.parse(source)
    return source


def build_parser_overlay(root: Path, output: Path) -> tuple[Path, dict[str, Any]]:
    """Freeze a serving-only overlay without modifying installed vLLM files."""
    matches = list(
        (root / ".venv-eval/lib").glob(
            "python*/site-packages/vllm/tool_parsers/gemma4_tool_parser.py"
        )
    )
    if len(matches) != 1:
        raise ValueError("Expected exactly one pinned serving parser")
    original = matches[0].read_bytes()
    if hashlib.sha256(original).hexdigest() != LEGACY_SHA256:
        raise ValueError("Installed Gemma4 parser differs from the audited source")
    patched = patch_parser(original.decode()).encode()
    digest = hashlib.sha256(patched).hexdigest()
    bootstrap = (
        "import hashlib\nimport importlib.abc\nimport importlib.util\n"
        "import sys\nfrom pathlib import Path\n\n"
        "class _Gemma4ParserFinder(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname != 'vllm.tool_parsers.gemma4_tool_parser':\n"
        "            return None\n"
        "        source = Path(__file__).with_name('gemma4_tool_parser.py')\n"
        f"        if hashlib.sha256(source.read_bytes()).hexdigest() != {digest!r}:\n"
        "            raise ImportError('Frozen Gemma4 parser overlay changed')\n"
        "        return importlib.util.spec_from_file_location(fullname, source)\n\n"
        "sys.meta_path.insert(0, _Gemma4ParserFinder())\n"
    )
    record = {
        "id": "gemma4-parser-progress-v1",
        "original_sha256": LEGACY_SHA256,
        "patched_sha256": digest,
        "bootstrap_sha256": hashlib.sha256(bootstrap.encode()).hexdigest(),
        "upstream_reference": UPSTREAM,
        "changes": "Cursor progress guards for malformed arrays/objects; ignore string-delimited brackets when scanning nested arrays. Existing scalar conversion retained.",
        "scope": "Serving subprocess import only; installed SDK/vLLM bytes, model, solver packages and scorer unchanged",
        "deployment_limitation": "Local runtime fix; competition serving parser parity requires separate verification",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "gemma4_tool_parser.py").write_bytes(patched)
    (output / "sitecustomize.py").write_text(bootstrap)
    (output / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
    return output, record


def apply_parser_overlay(server: Any, directory: Path) -> None:
    """Prepend the frozen parser import hook to this server's child environment."""
    import os

    original = server.build_env

    def environment() -> dict[str, str]:
        env = dict(original())
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(directory) + (os.pathsep + old if old else "")
        return env

    server.build_env = environment
