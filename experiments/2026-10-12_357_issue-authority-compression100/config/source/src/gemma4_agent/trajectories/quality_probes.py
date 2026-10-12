import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.sandbox import NativeSandbox


def public_probe_versions(
    sandbox: NativeSandbox,
    *,
    image: str,
    snapshot: Path,
    base: str,
    patch: Path,
    script: Path,
    identity: str,
    prepare_commands: list[list[str]],
) -> dict[str, Any]:
    """Execute one unchanged public probe in two independently clean environments."""
    versions = {}
    for version in ("base", "patched"):
        container = sandbox.start(image, snapshot, base, identity + ":" + version)
        try:
            sandbox.prepare(container, prepare_commands)
            if version == "patched":
                sandbox.copy_to(container, patch, "/tmp/production.diff", bootstrap=True)
                applied = sandbox.exec(
                    container,
                    "git apply --check /tmp/production.diff && git apply /tmp/production.diff",
                    timeout=60,
                )
                if applied.exit_code:
                    raise ValueError("Public probe patch application failed: " + applied.stderr)
                removed = sandbox.exec(container, "rm /tmp/production.diff", timeout=60)
                if removed.exit_code:
                    raise ValueError("Cannot isolate public probe from private patch attachment")
            sandbox.copy_to(container, script, "/tmp/public_probe.py", bootstrap=True)
            result = sandbox.exec(
                container,
                "PYTHONPATH=/workspace:/workspace/src python /tmp/public_probe.py",
                timeout=60,
            )
            versions[version] = asdict(result)
        finally:
            sandbox.stop(container)
    return versions


def run_public_probes(root: Path, specification: Path, output: Path) -> dict[str, Any]:
    """Run frozen issue-derived scripts without importing evaluator test patches."""
    if output.exists():
        raise ValueError("Preserve prior probe outputs; choose a fresh directory")
    spec = json.loads(specification.read_text())
    if digest(root / "manifest.json") != spec["cohort_sha256"]:
        raise ValueError("Cohort changed")
    if digest(root / "sft-audited.jsonl") != spec["dataset_sha256"]:
        raise ValueError("Dataset changed")
    manifest = json.loads((root / "manifest.json").read_text())
    prepared = []
    for item in spec["probes"]:
        iid = item["instance_id"]
        binding = manifest["bindings"][iid]
        script = specification.parent / item["script"]
        patch = root / "artifacts" / iid / "teacher-0" / "patch.diff"
        evidence = Path(binding["evidence"])
        snapshot = Path(binding["snapshot"])
        for path, expected in (
            (script, item["script_sha256"]),
            (patch, item["patch_sha256"]),
            (snapshot, binding["snapshot_sha256"]),
            (evidence / "config.json", binding["evidence_hashes"]["config.json"]),
            (evidence / "image-archive.json", binding["evidence_hashes"]["image-archive.json"]),
        ):
            if digest(path) != expected:
                raise ValueError("Frozen public probe input changed: " + str(path))
        prepared.append((item, binding, script, patch, evidence, snapshot))
    output.mkdir(parents=True)
    sandbox = NativeSandbox(spec["docker_host"], "public-quality-" + digest(specification)[:16])
    results = []
    try:
        for item, binding, script, patch, evidence, snapshot in prepared:
            profile = json.loads((evidence / "config.json").read_text())["repositories"][0]
            result = {
                **item,
                "versions": public_probe_versions(
                    sandbox,
                    image=sandbox.image(evidence),
                    snapshot=snapshot,
                    base=binding["base_commit"],
                    patch=patch,
                    script=script,
                    identity=str(output) + ":" + item["instance_id"],
                    prepare_commands=profile.get("prepare_commands", []),
                ),
            }
            results.append(result)
            write_json(output / (item["instance_id"] + ".json"), result)
    finally:
        sandbox.close()
    report = {
        "specification_sha256": digest(specification),
        "dataset_sha256": spec["dataset_sha256"],
        "results": results,
        "scope": "Public issue and neighboring behavior probes; no withheld test patch was applied",
    }
    write_json(output / "report.json", report)
    return report
