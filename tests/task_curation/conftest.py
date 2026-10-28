import io
import tarfile

import pytest

from gemma4_agent.task_curation.contracts import sha_file
from gemma4_agent.task_curation.patches import validated_test_patch
from gemma4_agent.trajectories.contracts import CollectionConfig


@pytest.fixture
def config():
    return CollectionConfig(
        docker_host="unused",
        gemma_tokenizer="unused",
        teacher_tokenizer="unused",
        teacher_protocol="deepseek_vllm",
        model="deepseek-v4.1-flash-local",
        structured_output="json_schema",
        teacher_encoding_path="unused",
        teacher_encoding_sha256="a" * 64,
        planner_output_tokens=65536,
        teacher_context_tokens=131072,
    )


@pytest.fixture
def source(tmp_path):
    base = "def label():\n    return None\n"
    tests = {
        "tests/test_label.py": "from label import label\n\ndef test_label():\n    assert label()\n"
    }
    task = {
        "repo": "synthetic/simple",
        "base_commit": "a" * 40,
        "problem_statement": "label() must return the string 'ok'.\n",
        "patch": "--- a/label.py\n+++ b/label.py\n@@ -1,2 +1,2 @@\n def label():\n-    return None\n+    return 'ok'\n",
        "test_patch": validated_test_patch(tests, {}),
        "FAIL_TO_PASS": ["old-label"],
        "PASS_TO_PASS": ["old-regression"],
    }
    snapshot = tmp_path / "base.tgz"
    with tarfile.open(snapshot, "w:gz") as archive:
        data = base.encode()
        member = tarfile.TarInfo("label.py")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    return (
        {
            "task_id": "synthetic-simple",
            "task": task,
            "provenance": {},
            "snapshot": str(snapshot),
            "snapshot_sha256": sha_file(snapshot),
        },
        tests,
        {"label.py": base},
    )
