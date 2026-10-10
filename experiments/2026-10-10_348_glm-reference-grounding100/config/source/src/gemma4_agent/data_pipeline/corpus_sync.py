import fcntl
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.corpus_export import export_corpus
from gemma4_agent.data_pipeline.mass_verification import VerificationQueue
from gemma4_agent.data_pipeline.models import sha256, write_json


def publication_signature(run: Path, review_roots: list[Path]) -> str:
    queue = VerificationQueue(run / "queue.sqlite3")
    records = []
    for row in queue.rows():
        if row["state"] != "native_accepted":
            continue
        source = Path(row["result_path"]).parent
        reviews = [source / "quality-review.json"] + [
            root / "candidates" / row["task_id"] / "quality-review.json" for root in review_roots
        ]
        records.append(
            [
                row["task_id"],
                row["candidate_hash"],
                row["result_path"],
                [sha256(path.read_bytes()) for path in reviews if path.exists()],
            ]
        )
    records.sort(key=lambda record: record[0])
    return sha256(json.dumps([records, queue.report()["complete_execution"]], sort_keys=True))


def sync_once(run: Path, output: Path, review_roots: list[Path]) -> dict[str, Any]:
    storage = output.parent / ("." + output.name + "-publisher")
    storage.mkdir(parents=True, exist_ok=True)
    with (storage / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = storage / "publication.json"
        previous = json.loads(state_path.read_text()) if state_path.exists() else {}
        signature = publication_signature(run, review_roots)
        if previous.get("signature") == signature and output.is_symlink():
            return previous
        generation = storage / ("release-" + uuid.uuid4().hex)
        try:
            manifest = export_corpus(run, generation, review_roots=review_roots, allow_partial=True)
            # Capture before export: concurrent successes trigger the following refresh.
            link = storage / "next-link"
            link.unlink(missing_ok=True)
            link.symlink_to(generation)
            if output.exists() and not output.is_symlink():
                backup = storage / "initial-release"
                if backup.exists():
                    raise ValueError("Existing publication backup requires inspection")
                output.rename(backup)
                try:
                    os.replace(link, output)
                except BaseException:
                    backup.rename(output)
                    raise
            else:
                os.replace(link, output)
        except BaseException:
            shutil.rmtree(generation, ignore_errors=True)
            shutil.rmtree(generation.with_name(generation.name + ".partial"), ignore_errors=True)
            raise
        history = [*previous.get("generations", []), generation.name]
        state = {
            "signature": signature,
            "published_at": time.time(),
            "accepted_count": manifest["accepted_count"],
            "known_quality_excluded": len(manifest["known_quality_excluded"]),
            "output": str(output),
            "generations": history[-3:],
        }
        write_json(state_path, state)
        for name in history[:-3]:
            if name.startswith("release-") and Path(name).name == name:
                shutil.rmtree(storage / name)
        return state


def sync_forever(run: Path, output: Path, review_roots: list[Path], interval: float) -> None:
    if interval <= 0:
        raise ValueError("Publication interval must be positive")
    storage = output.parent / ("." + output.name + "-publisher")
    storage.mkdir(parents=True, exist_ok=True)
    with (storage / "service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            started = time.time()
            try:
                publication = sync_once(run, output, review_roots)
                status = {"status": "running", "publication": publication}
            except Exception as error:
                status = {"status": "retrying", "error": str(error)}
            write_json(
                storage / "status.json", {**status, "checked_at": time.time(), "pid": os.getpid()}
            )
            time.sleep(max(1, interval - (time.time() - started)))
