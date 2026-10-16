import re
from dataclasses import dataclass

MAX_CONFIG_BYTES = 4096
CONFIG_VALUES = (
    ("repositoryformatversion", ("0",)),
    ("filemode", ("true", "false")),
    ("bare", ("false",)),
    ("logallrefupdates", ("true", "false")),
    ("autocrlf", ("false", "true", "input")),
    ("eol", ("lf", "crlf", "native")),
)
REQUIRED_CONFIG_KEYS = frozenset(("repositoryformatversion", "filemode", "bare"))


@dataclass(frozen=True)
class BoundedGitConfig:
    """Original bytes and explicit ordered values in the supported single-file syntax."""

    original_bytes: bytes
    values: tuple[tuple[str, str], ...]


def parse_bounded_git_config(raw: bytes) -> BoundedGitConfig:
    """Parse a conservative config subset without reading files or invoking Git.

    This checks one supplied file, not effective Git configuration. Origin, other
    config sources, attributes, filesystem ownership and concurrent mutation are
    outside this function. A parsed file does not authorize a collector or prove
    that Git cannot invoke helpers. Optional absent values remain absent.
    """
    if type(raw) is not bytes or len(raw) > MAX_CONFIG_BYTES:
        raise ValueError("Git config requires at most 4096 original bytes")
    if any(byte not in (9, 10, 13) and not 32 <= byte <= 126 for byte in raw):
        raise ValueError("Git config contains unsupported non-ASCII or control bytes")
    text = raw.decode("ascii")
    if "\r" in text.replace("\r\n", ""):
        raise ValueError("Git config supports LF or CRLF line endings only")
    allowed = dict(CONFIG_VALUES)
    values: dict[str, str] = {}
    saw_core = False
    for line in text.split("\n"):
        stripped = line.removesuffix("\r").strip(" \t")
        if not stripped:
            continue
        if stripped == "[core]" and not saw_core:
            saw_core = True
            continue
        match = re.fullmatch(r"([a-z]+)[ \t]*=[ \t]*([a-z0-9]+)", stripped)
        if not saw_core or match is None:
            raise ValueError("Git config requires one lower-case core section and scalar entries")
        key, value = match.groups()
        if key not in allowed or value not in allowed[key]:
            raise ValueError("Git config contains an unsupported key or value")
        if key in values:
            raise ValueError("Git config contains a duplicate key")
        values[key] = value
    if not saw_core or not values.keys() >= REQUIRED_CONFIG_KEYS:
        raise ValueError("Git config is missing an explicit required core setting")
    return BoundedGitConfig(raw, tuple((f"core.{key}", value) for key, value in values.items()))
