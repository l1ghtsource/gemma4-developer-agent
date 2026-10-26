import gzip
import json
from pathlib import Path
from typing import Any


def saved_cost(root: Path) -> dict[str, Any]:
    requests = known = uncosted = non_success = 0
    prompt = completion = reasoning = 0
    identifiers = []
    errors = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        request_path = directory / "requests.jsonl.gz"
        response_path = directory / "provider.jsonl.gz"
        try:
            if request_path.exists():
                with gzip.open(request_path, "rt") as stream:
                    requests += sum(1 for _ in stream)
            if not response_path.exists():
                continue
            with gzip.open(response_path, "rt") as stream:
                for line in stream:
                    row = json.loads(line)
                    payload = row.get("response")
                    if not isinstance(payload, dict):
                        payload = {}
                    identifier = payload.get("id")
                    identifiers.append(identifier)
                    usage = payload.get("usage") or {}
                    non_success += row.get("status_code") != 200
                    if any(
                        type(usage.get(key)) is not int
                        for key in ["prompt_tokens", "completion_tokens"]
                    ):
                        uncosted += 1
                        continue
                    known += 1
                    prompt += usage["prompt_tokens"]
                    completion += usage["completion_tokens"]
                    details = usage.get("completion_tokens_details") or {}
                    reasoning += details.get("reasoning_tokens", 0) or 0
        except (OSError, ValueError, EOFError) as exc:
            errors.append({"path": str(directory), "error": str(exc)})
    unknown = requests - len(identifiers)
    valid_ids = [i for i in identifiers if isinstance(i, str) and i]
    return {
        "requests": requests,
        "responses": len(identifiers),
        "known_costed": known,
        "unknown": unknown,
        "uncosted": uncosted,
        "non_success": non_success,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reported_reasoning_tokens_included_in_completion": reasoning,
        "response_ids": identifiers,
        "duplicate_ids": len(valid_ids) - len(set(valid_ids)),
        "journal_errors": errors,
        "cost_complete": not errors and unknown == 0 and uncosted == 0,
    }
