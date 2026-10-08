import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

REPOGRAPH_COMMIT = "6c3977d87845993bf2c0359b4ac752278d7f3c45"
GRAPH_SOURCE_SHA256 = {
    "construct_graph.py": "6fe72908e8334dc9bcd2a9ca330a05269b63c99659e135bf7e77bbbb2cdad5f3",
    "utils.py": "d16398a7ac11c46f3c3f81f7bf89ee6601944051597cd294f975d31b56ed7493",
    "graph_searcher.py": "3c301472f019724ec6653d363586153d122317b2f9e51286f4546c5ea132c90b",
}
GRAPH_EDITS = (
    (
        "utils.py",
        "            relative_root = repo_name\n",
        '            relative_root = ""\n',
        "Root files use the same relative paths as the original tag reader",
    ),
    (
        "utils.py",
        "        for part in relative_root.split(os.sep):\n",
        "        for part in relative_root.split(os.sep):\n"
        "            if not part:\n"
        "                continue\n",
        "The root directory does not introduce an empty path component",
    ),
    (
        "utils.py",
        "isinstance(n, ast.FunctionDef)",
        "isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))",
        "Async methods captured by tree-sitter also exist in the AST lookup",
    ),
    (
        "utils.py",
        "elif isinstance(node, ast.FunctionDef) and not isinstance(\n"
        "            node, ast.AsyncFunctionDef\n"
        "        ):",
        "elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):",
        "Async functions captured by tree-sitter also exist in the AST lookup",
    ),
    (
        "construct_graph.py",
        "    def tag_to_graph(self, tags):\n",
        "    def tag_to_graph(self, tags):\n"
        "        tags = [tag._asdict() if hasattr(tag, '_asdict') else tag for tag in tags]\n",
        "Original Tag namedtuples cross the graph builder's dictionary interface",
    ),
    (
        "construct_graph.py",
        "info='\\n'.join(class_functions),",
        "info='\\t'.join(class_functions),",
        "Class method serialization matches the original graph reader's tab separator",
    ),
    (
        "construct_graph.py",
        "category = 'class' if 'class ' in cur_cdl else 'function'",
        "category = 'class' if tag.endswith('.class') else 'function'",
        "Tree-sitter capture types identify classes; quoted words do not change tag types",
    ),
    (
        "construct_graph.py",
        '        code = code.replace("False", "_False")\n'
        '        code = code.replace("True", "_True")\n',
        "",
        "Python3 literals and identifier spellings remain consistent with the AST lookup",
    ),
)


def prepare_repograph_source(source: Path, target: Path) -> dict[str, Any]:
    """Copy the pinned graph builder with explicit repairs to its internal interfaces."""
    if target.exists():
        raise FileExistsError(target)
    originals = {name: (source / "repograph" / name).read_bytes() for name in GRAPH_SOURCE_SHA256}
    if any(
        hashlib.sha256(content).hexdigest() != GRAPH_SOURCE_SHA256[name]
        for name, content in originals.items()
    ):
        raise ValueError("RepoGraph builder differs from the pinned source")
    patched = {name: content.decode() for name, content in originals.items()}
    edits = []
    for name, before, after, reason in GRAPH_EDITS:
        if patched[name].count(before) != 1:
            raise ValueError(f"RepoGraph compatibility edit is ambiguous: {reason}")
        patched[name] = patched[name].replace(before, after, 1)
        edits.append({"path": name, "before": before, "after": after, "reason": reason})
    for name, content in patched.items():
        compile(content, name, "exec")
    target.mkdir(parents=True)
    for name, content in patched.items():
        (target / name).write_text(content)
    manifest = {
        "schema_version": "repograph_bridge_v1",
        "upstream_url": "https://github.com/ozyyshr/RepoGraph",
        "upstream_commit": REPOGRAPH_COMMIT,
        "files": {
            name: {
                "original_sha256": hashlib.sha256(originals[name]).hexdigest(),
                "adapted_sha256": hashlib.sha256(content.encode()).hexdigest(),
            }
            for name, content in patched.items()
        },
        "edits": edits,
        "execution": "Run the builder inside the prepared task sandbox; its original import inspection executes repository imports",
        "limitations": "Original symbol names, definition/reference edges and neighborhood retrieval remain; these repairs do not provide a complete directed call graph",
    }
    (target / "compatibility.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def collect_repograph_outputs(raw: Path, target: Path, instance_id: str) -> dict[str, Any]:
    """Preserve native outputs and bridge its JSONL tags to the original consumer schema."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", instance_id):
        raise ValueError("Invalid RepoGraph instance ID")
    graph = raw / "graph.pkl"
    tags_path = raw / "tags.json"
    if not graph.is_file() or not graph.stat().st_size:
        raise ValueError("Original RepoGraph CLI did not produce a graph")
    tags = [json.loads(line) for line in tags_path.read_text().splitlines() if line.strip()]
    required = {"fname", "rel_fname", "line", "name", "kind", "category", "info"}
    if not tags or any(not isinstance(tag, dict) or not required <= tag.keys() for tag in tags):
        raise ValueError("Original RepoGraph CLI did not produce its complete tag schema")
    graph_target = target / f"{instance_id}.pkl"
    tags_target = target / f"tags_{instance_id}.json"
    if graph_target.exists() or tags_target.exists():
        raise FileExistsError("RepoGraph consumer artifacts already exist")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(graph, graph_target)
    tags_target.write_text(json.dumps(tags, indent=2) + "\n")
    return {
        "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
        "raw_tags_sha256": hashlib.sha256(tags_path.read_bytes()).hexdigest(),
        "consumer_tags_sha256": hashlib.sha256(tags_target.read_bytes()).hexdigest(),
        "n_tags": len(tags),
        "change": "Native graph bytes are unchanged; the native JSONL tag records are serialized as one JSON array for the original Agentless consumer",
    }
