from dataclasses import FrozenInstanceError
from typing import cast

import pytest

from gemma4_agent.trajectories.revision_config import MAX_CONFIG_BYTES, parse_bounded_git_config

BASE = b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n"


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
@pytest.mark.parametrize("final_newline", [True, False])
def test_preserves_original_bytes_order_and_optional_absence(
    newline: bytes, final_newline: bool
) -> None:
    raw = BASE.replace(b"\n", newline)
    if not final_newline:
        raw = raw.removesuffix(newline)
    parsed = parse_bounded_git_config(raw)
    assert parsed.original_bytes is raw
    assert parsed.values == (
        ("core.repositoryformatversion", "0"),
        ("core.filemode", "true"),
        ("core.bare", "false"),
    )


@pytest.mark.parametrize("filemode", ["true", "false"])
@pytest.mark.parametrize("autocrlf", ["false", "true", "input"])
@pytest.mark.parametrize("eol", ["lf", "crlf", "native"])
def test_keeps_normalization_settings_without_computing_effective_behavior(
    filemode: str, autocrlf: str, eol: str
) -> None:
    raw = BASE.replace(b"filemode = true", f"filemode = {filemode}".encode())
    raw += f"  autocrlf\t= {autocrlf}\n eol={eol}\n".encode()
    parsed = parse_bounded_git_config(raw)
    assert parsed.original_bytes == raw
    assert parsed.values[-2:] == (("core.autocrlf", autocrlf), ("core.eol", eol))


@pytest.mark.parametrize("value", ["true", "false"])
def test_preserves_explicit_log_setting_and_blank_space(value: str) -> None:
    raw = b" \t\n" + BASE + f"\n\tlogallrefupdates = {value} \t\n".encode()
    assert parse_bounded_git_config(raw).values[-1] == ("core.logallrefupdates", value)


@pytest.mark.parametrize(
    "extra",
    [
        b"fsmonitor = false\n",
        b"hooksPath = /tmp/hooks\n",
        b"excludesfile = /tmp/ignore\n",
        b"attributesfile = /tmp/attrs\n",
        b"worktree = /tmp/other\n",
        b"unknown = false\n",
        b"[include]\npath = /tmp/extra\n",
        b'[includeIf "gitdir:/tmp/"]\npath = extra\n',
        b'[filter "arbitrary-new-driver"]\nclean = sentinel\n',
        b'[diff "arbitrary-new-driver"]\ntextconv = sentinel\n',
        b'[remote "origin"]\nurl = example\n',
        b"[extensions]\nobjectformat = sha256\n",
        b"[core]\n",
        b"[CORE]\n",
        b"[core.other]\n",
        b"bare = false\n",
        b"Bare = false\n",
        b"autocrlf = yes\n",
        b"autocrlf = TRUE\n",
        b"eol = unknown\n",
        b"filemode\n",
        b"logallrefupdates =\n",
        b'eol = "lf"\n',
        b"eol = lf # comment\n",
        b"eol = lf ; comment\n",
        b"# comment\n",
        b"; comment\n",
        b"eol = l\\\nf\n",
        b"eol = l\\tf\n",
        b"eol = lf\neol = crlf\n",
        b"eol = lf\nEOL = crlf\n",
        b"eol = lf\r",
    ],
)
def test_refuses_unsupported_or_ambiguous_config_instead_of_stripping(extra: bytes) -> None:
    with pytest.raises(ValueError, match="Git config"):
        parse_bounded_git_config(BASE + extra)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"[core]\n",
        BASE.replace(b"[core]\n", b""),
        BASE.replace(b"[core]", b"[Core]"),
        BASE.replace(b"repositoryformatversion = 0\n", b""),
        BASE.replace(b"filemode = true\n", b""),
        BASE.replace(b"bare = false\n", b""),
        BASE.replace(b"repositoryformatversion = 0", b"repositoryformatversion = 1"),
        BASE.replace(b"bare = false", b"bare = true"),
        BASE.replace(b"filemode = true", b"filemode = 1"),
        BASE.replace(b"[core]", b"[core] # comment"),
        BASE.replace(b"[core]", b'[core "subsection"]'),
        BASE.replace(b"\n", b"\r"),
        b"\xef\xbb\xbf" + BASE,
    ],
)
def test_requires_explicit_nonbare_format_zero_profile(raw: bytes) -> None:
    with pytest.raises(ValueError, match="Git config"):
        parse_bounded_git_config(raw)


@pytest.mark.parametrize("byte", [0, 1, 8, 11, 12, 27, 31, 127, 128, 255])
def test_refuses_control_or_nonascii_bytes(byte: int) -> None:
    with pytest.raises(ValueError, match="unsupported non-ASCII or control bytes"):
        parse_bounded_git_config(BASE + bytes((byte,)))


def test_enforces_original_byte_bound() -> None:
    raw = BASE + b" " * (MAX_CONFIG_BYTES - len(BASE))
    assert parse_bounded_git_config(raw).original_bytes == raw
    with pytest.raises(ValueError, match="at most 4096 original bytes"):
        parse_bounded_git_config(raw + b" ")


@pytest.mark.parametrize("raw", [None, "[core]", bytearray(BASE), memoryview(BASE)])
def test_requires_bytes_without_coercion(raw: object) -> None:
    with pytest.raises(ValueError, match="original bytes"):
        parse_bounded_git_config(cast(bytes, raw))


@pytest.mark.parametrize("field", ["original_bytes", "values"])
def test_result_is_immutable(field: str) -> None:
    parsed = parse_bounded_git_config(BASE)
    with pytest.raises(FrozenInstanceError, match="cannot assign to field"):
        setattr(parsed, field, b"")
