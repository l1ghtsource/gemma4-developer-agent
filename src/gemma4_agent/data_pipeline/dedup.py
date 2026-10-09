import math
import re
from collections import defaultdict

from datasketch import MinHash

from gemma4_agent.data_pipeline.models import Candidate


def shingles(text: str) -> set[str]:
    tokens = re.findall(r"\w+", text.lower())
    return {" ".join(tokens[i : i + 5]) for i in range(max(1, len(tokens) - 4))}


def signature(text: str) -> MinHash:
    result = MinHash(num_perm=128, seed=42)
    for item in sorted(shingles(text)):
        result.update(item.encode())
    return result


def duplicate_edges(candidates: list[Candidate], threshold: float) -> list[dict[str, str]]:
    if not 0 < threshold <= 1:
        raise ValueError("Similarity threshold must be in (0, 1]")
    hashes = {c.task_id: signature(c.problem_statement) for c in candidates}
    buckets: dict[tuple[object, ...], list[int]] = defaultdict(list)
    # More bands than allowed mismatches guarantee a collision for every pair
    # passing the existing MinHash threshold. Exact shingle confirmation is unchanged.
    bands = 129 - math.ceil(128 * threshold)
    for index, candidate in enumerate(candidates):
        keys: list[tuple[object, ...]] = [
            ("patch", candidate.patch_sha256),
            ("tests", candidate.test_patch_sha256),
            ("base", candidate.family, candidate.base_commit),
            *[("issue", candidate.repo.lower(), number) for number in candidate.issue_numbers],
            *[("url", url) for url in candidate.issue_urls],
        ]
        values = hashes[candidate.task_id].hashvalues
        keys.extend(
            ("band", band, values[band * 128 // bands : (band + 1) * 128 // bands].tobytes())
            for band in range(bands)
        )
        for key in set(keys):
            buckets[key].append(index)
    pairs = set()
    for indices in buckets.values():
        pairs.update(
            (left, right)
            for position, left in enumerate(indices)
            for right in indices[position + 1 :]
        )
    edges = []
    for left_index, right_index in sorted(pairs):
        left, right = candidates[left_index], candidates[right_index]
        same_family = left.family == right.family
        reason = ""
        if left.patch_sha256 == right.patch_sha256:
            reason = "production_patch"
        elif left.test_patch_sha256 == right.test_patch_sha256:
            reason = "test_patch"
        elif (
            left.repo.lower() == right.repo.lower()
            and set(left.issue_numbers) & set(right.issue_numbers)
        ) or set(left.issue_urls) & set(right.issue_urls):
            reason = "issue_chain"
        elif same_family and left.base_commit == right.base_commit:
            reason = "base_component"
        elif hashes[left.task_id].jaccard(hashes[right.task_id]) >= threshold:
            a, b = shingles(left.problem_statement), shingles(right.problem_statement)
            if len(a & b) / max(1, len(a | b)) >= threshold:
                reason = "problem_similarity"
        if reason:
            edges.append({"left": left.task_id, "right": right.task_id, "reason": reason})
    return edges


def excluded_duplicates(candidates: list[Candidate], threshold: float) -> dict[str, str]:
    groups = {c.task_id: {c.task_id} for c in candidates}
    for edge in duplicate_edges(candidates, threshold):
        merged = groups[edge["left"]] | groups[edge["right"]]
        for task_id in merged:
            groups[task_id] = merged
    pools = {c.task_id: c.pool for c in candidates}
    excluded = {}
    for task_id, group in groups.items():
        if len({pools[key] for key in group}) > 1:
            excluded[task_id] = "cross_pool_duplicate_component"
        elif task_id != min(group):
            excluded[task_id] = "duplicate_component"
    return excluded
