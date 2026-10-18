import re
from pathlib import Path, PurePosixPath


def assertion_grounding_policy() -> str:
    """Share semantic scope instructions without changing evidence or forcing a verdict."""
    return (Path(__file__).parent / "prompts/natural_assertion_grounding.md").read_text()


def literal_navigation_hypothesis(text: str) -> bool:
    """Recognize a path-only uncertain location, without any implementation predicate."""
    match = re.fullmatch(
        r"In[ \t]+(?P<quote>`?)(?P<path>[A-Za-z0-9_/-][A-Za-z0-9_./-]*\.py)"
        r"(?P=quote)[ \t]+(?:probably|perhaps|maybe)\.",
        text.strip(),
        flags=re.I,
    )
    if match is None:
        return False
    path = PurePosixPath(match["path"])
    return (
        not path.is_absolute()
        and path.as_posix() == match["path"]
        and not any(part in {".", "..", ".git"} for part in path.parts)
    )
