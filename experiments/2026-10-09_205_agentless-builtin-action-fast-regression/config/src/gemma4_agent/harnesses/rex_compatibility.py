import hashlib
from pathlib import Path

SPLIT_MARKER = "    parsed = bashlex.parse(inpt)\n    cmd_strings = []"
HEREDOC_FALLBACK = """    parsed = bashlex.parse(inpt)

    def has_heredoc(node):
        if getattr(node, "heredoc", None) is not None:
            return True
        return any(has_heredoc(part) for part in getattr(node, "parts", []))

    if any(has_heredoc(node) for node in parsed):
        raise NotImplementedError("Preserve heredoc bytes through the original raw-command fallback")
    cmd_strings = []"""


def patch_rex_heredocs(site: Path) -> dict[str, str]:
    """Patch an isolated copy of ReX 1.4's splitter, preserving its original execution fallback."""
    path = site / "swerex/runtime/local.py"
    original = path.read_bytes()
    source = original.decode()
    if source.count(SPLIT_MARKER) != 1:
        raise ValueError(
            "ReX source does not match the pinned splitter; refusing an ambiguous patch"
        )
    patched = source.replace(SPLIT_MARKER, HEREDOC_FALLBACK, 1).encode()
    path.write_bytes(patched)
    return {
        "path": "swerex/runtime/local.py",
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "patched_sha256": hashlib.sha256(patched).hexdigest(),
        "change": "Heredoc syntax selects the existing raw-command/unique-terminator fallback instead of lossy AST command splitting",
        "upstream": "https://github.com/SWE-agent/SWE-ReX/blob/v1.4.0/src/swerex/runtime/local.py",
    }
