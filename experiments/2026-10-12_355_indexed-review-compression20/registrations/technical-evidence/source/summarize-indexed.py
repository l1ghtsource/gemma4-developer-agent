import gzip
import hashlib
import json
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


BASE = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
DIAG = BASE / ".runtime/diagnostics/teacher-factory/20261012/compression-refinement"
DEST = BASE / "experiments/2026-10-12_355_indexed-review-compression20/registrations/technical-evidence"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fresh_cost(root: Path) -> dict:
    total = Counter()
    unknown = []
    for directory in root.glob("artifacts/*/teacher-*/compressed-*"):
        for requests in directory.rglob("requests.jsonl.gz"):
            stage = requests.parent
            with gzip.open(requests, "rt") as stream:
                request_count = sum(1 for _ in stream)
            provider = stage / "provider.jsonl.gz"
            response_count = 0
            if provider.exists():
                with gzip.open(provider, "rt") as stream:
                    response_count = sum(1 for _ in stream)
            total["requests"] += request_count
            total["responses"] += response_count
            usage_file = stage / "usage.json"
            calls = json.loads(usage_file.read_text()).get("calls", []) if usage_file.exists() else []
            if request_count != response_count or len(calls) != response_count:
                unknown.append({"stage": str(stage), "requests": request_count, "responses": response_count, "usage_calls": len(calls)})
            for call in calls:
                total["calls_with_usage"] += 1
                usage = call["usage"]
                for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
                    if usage.get(key) is not None:
                        total[key] += usage[key]
                total["sum_call_wall_s"] += call["wall_s"]
    return dict(total) | {"unknown": unknown, "inherited_judging_teacher_excluded": True}


def main() -> None:
    if DEST.exists():
        raise ValueError("Technical analysis already registered")
    (DEST / "source").mkdir(parents=True)
    shutil.copyfile(Path(__file__), DEST / "source/summarize-indexed.py")
    registration = {"schema": "indexed_capability_read_only_analysis_v1", "source_sha256": sha(Path(__file__)), "registered_at_utc": datetime.now(UTC).isoformat(), "inputs": {}}
    for version in ("v2", "v3"):
        root = DIAG / f"capability-indexed-{version}"
        registration["inputs"][version] = {"audit_sha256": sha(root / "sft-audit.json"), "input_registration_sha256": sha(DIAG / f"indexed-capability-{version}-registration.json")}
    (DEST / "registration.json").write_text(json.dumps(registration, indent=2) + "\n")
    reports = {}
    for version in ("v2", "v3"):
        root = DIAG / f"capability-indexed-{version}"
        ids = json.loads((DIAG / f"indexed-capability-{version}-ids.json").read_text())
        audit = json.loads((root / "sft-audit.json").read_text())
        output = DEST / version
        output.mkdir()
        shutil.copyfile(root / "sft-audit.json", output / "audit.json")
        shutil.copyfile(DIAG / f"indexed-capability-{version}-registration.json", output / "input-registration.json")
        outcomes = {}
        for iid in ids:
            result = root / "artifacts" / iid / "result.json"
            row = json.loads(result.read_text())
            outcomes[iid] = {"accepted": row["accepted"], "result_sha256": sha(result), "compression_errors": [c.get("error") for a in row["attempts"] for c in a.get("compressions", []) if c.get("error")]}
        reports[version] = {"diagnostic_only": True, "planned": 4, "completed": len(outcomes), "audit_accepted": audit["accepted"], "additional_audit_rejections": audit["additional_audit_rejections"], "outcomes": outcomes, "fresh_provider_cost": fresh_cost(root)}
    payload = {"schema": "indexed_capability_comparison_v1", "reports": reports, "training_records_exported_from_fixtures": 0, "inherited_parent_unknown_usage": "Two interrupted parent353 sessions; excluded from fresh diagnostic cost", "v1_preparation_failure": "Missing unidiff import before registration/inference; source/policy partial artifacts preserved", "source_scope": "Original registered input files unchanged; generated Python bytecode is excluded and disabled in355"}
    (DEST / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({v: {"accepted": r["audit_accepted"], "fresh_cost": r["fresh_provider_cost"]} for v, r in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
