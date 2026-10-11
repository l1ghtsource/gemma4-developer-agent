import hashlib
from collections.abc import Sequence


def fixed_search_cohort(ids: Sequence[str], size: int, *, seed: str) -> list[str]:
    """Select by stable identity hashes, then preserve the immutable source order."""
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(not iid or iid.strip() != iid for iid in ids)
        or not seed
        or not 0 < size <= len(ids)
    ):
        raise ValueError("Supply unique nonempty IDs, a seed and a valid cohort size")
    ranked = sorted(ids, key=lambda iid: (hashlib.sha256(f"{seed}\0{iid}".encode()).digest(), iid))
    selected = set(ranked[:size])
    return [iid for iid in ids if iid in selected]
