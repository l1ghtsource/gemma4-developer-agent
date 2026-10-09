import ast
import shutil
from pathlib import Path

import yaml

from scripts.runtime.runtime_tools import sha256


def extract_definitions(path: Path, names: list[str]) -> str:
    """Copy reviewed definitions exactly, excluding upstream downloads and entrypoints."""
    text = path.read_text()
    tree = ast.parse(text)
    definitions = {
        node.name: ast.get_source_segment(text, node)
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    }
    if missing := set(names) - definitions.keys():
        raise ValueError(f"Missing upstream definitions: {sorted(missing)}")
    return "\n\n".join(str(definitions[name]) for name in names)


def skill(path: Path, name: str, description: str, instructions: str, tools: list[str]) -> None:
    (path / "scripts").mkdir(parents=True)
    (path / "references").mkdir()
    frontmatter = yaml.safe_dump(
        {
            "name": name,
            "description": description,
            "metadata": {"adk_additional_tools": tools},
        },
        sort_keys=False,
    )
    (path / "SKILL.md").write_text("---\n" + frontmatter + "---\n\n" + instructions)


def transfer_agentless(source: Path, submission: Path, tools: list[str]) -> dict[str, str]:
    """Transfer native AST, numbered context, editing and syntax helpers without model APIs."""
    selections = {
        "get_repo_structure/get_repo_structure.py": ["parse_python_file", "create_structure"],
        "agentless/util/preprocess_data.py": [
            "line_wrap_content",
            "show_project_structure",
            "filter_out_test_files",
            "filter_none_python",
        ],
        "agentless/util/postprocess_data.py": ["check_syntax", "parse_str_replace_edit_commands"],
    }
    names = [name for selected in selections.values() for name in selected]
    native = "import ast\nimport os\n\n" + "\n\n".join(
        extract_definitions(source / relative, selected)
        for relative, selected in selections.items()
    )
    cli = Path(__file__).parent / "assets/agentless_cli.py"
    native += "\n\n" + cli.read_text()
    bindings = "{" + ", ".join(f"{name!r}: {name}" for name in names) + "}"
    instructions = (
        "Use the transferred Agentless helpers with run_skill_script, file_path scripts/tools.py. "
        "Supply args as a list of CLI strings. Operations: tree; outline --path file.py; "
        "context --path file.py --start 10 --end 60. Paths refer to /workspace. "
        "The native parser reports synchronous functions/classes and their line intervals. "
        "It does not provide LibCST skeleton compression or complete async symbol coverage.\n"
    )
    for read_only in (True, False):
        name = "agentless-read" if read_only else "agentless-tools"
        path = submission / "skills" / name
        skill(
            path,
            name,
            "Native Agentless repository inspection"
            if read_only
            else "Native Agentless inspection and patch utilities",
            instructions,
            tools,
        )
        if not read_only:
            with (path / "SKILL.md").open("a") as stream:
                stream.write(
                    "Apply edits with args [apply, --path, file.py, --commands, JSON]. "
                    "JSON is a list of dictionaries using command=str_replace, old_str, new_str "
                    "or command=insert, insert_line, new_str. Native syntax checking rejects invalid Python "
                    "before writing. Re-read the file and run visible tests after an edit.\n"
                )
        (path / "scripts/tools.py").write_text(
            native
            + f"\n\nif __name__ == '__main__':\n    main({bindings}, read_only={read_only!r})\n"
        )
        shutil.copyfile(source / "LICENSE", path / "references/LICENSE.md")
    return {relative: sha256(source / relative) for relative in selections} | {
        "adapter/assets/agentless_cli.py": sha256(cli),
        "adapter/transfer.py": sha256(Path(__file__)),
    }


def transfer_swe_editor(source: Path, submission: Path, tools: list[str]) -> dict[str, str]:
    """Package the unmodified native editor and registry behind a sandbox CLI shim."""
    path = submission / "skills/swe-editor"
    skill(
        path,
        "swe-editor",
        "SWE-agent native persistent view, edit and undo tool",
        (
            "Use run_skill_script with skill_name swe-editor and file_path scripts/editor.py. "
            "Pass args as a list matching the native CLI: [view, /workspace/file.py, --view_range, 10, 60], "
            "[str_replace, /workspace/file.py, --old_str, old text, --new_str, new text], "
            "[insert, /workspace/file.py, --insert_line, 10, --new_str, inserted text], "
            "[create, /workspace/new.py, --file_text, content], or [undo_edit, /workspace/file.py]. "
            "The replacement must match uniquely. The pinned native undo_edit implementation does "
            "not persist file history across CLI calls; preserve old content for rollback instead. "
            "Native views cap output at 16000 characters. Filemap uses the native text fallback when "
            "tree-sitter dependencies are absent. Shell commands still use run_command.\n"
        ),
        tools,
    )
    assets = path / "assets"
    assets.mkdir()
    files = {
        "tools/edit_anthropic/bin/str_replace_editor": "editor_native.py",
        "tools/registry/lib/registry.py": "registry.py",
    }
    for relative, name in files.items():
        shutil.copyfile(source / relative, assets / name)
    shutil.copyfile(source / "LICENSE", path / "references/LICENSE.md")
    (path / "scripts/editor.py").write_text(
        "import os\nimport subprocess\nimport sys\nfrom pathlib import Path\n\n"
        "assets = Path(__file__).resolve().parents[1] / 'assets'\n"
        "environment = os.environ.copy()\n"
        "environment['PYTHONPATH'] = str(assets)\n"
        "environment['SWE_AGENT_ENV_FILE'] = '/tmp/swe_editor_registry.json'\n"
        "environment['USE_FILEMAP'] = 'true'\n"
        "environment['USE_LINTER'] = 'false'\n"
        "result = subprocess.run([sys.executable, str(assets / 'editor_native.py'), *sys.argv[1:]], "
        "cwd='/workspace', env=environment, capture_output=True, text=True)\n"
        "sys.stdout.write(result.stdout)\nsys.stderr.write(result.stderr)\nsys.exit(result.returncode)\n"
    )
    return {relative: sha256(source / relative) for relative in files} | {
        "adapter/transfer.py": sha256(Path(__file__)),
    }
