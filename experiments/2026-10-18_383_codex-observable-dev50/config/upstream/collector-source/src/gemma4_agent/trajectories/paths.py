from pathlib import PurePosixPath
from typing import Any


def workspace_path(value: Any) -> str | None:
    """Compare equivalent workspace names without rewriting executed tool arguments."""
    if not isinstance(value, str):
        return None
    return str(PurePosixPath(value)).removeprefix("/workspace/")
