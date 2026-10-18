import json
import shutil
import subprocess
from pathlib import Path

from gemma4_agent.data_pipeline.models import sha256, write_json
from gemma4_agent.data_pipeline.package_builder import isolated_package_command


def prepare_conda_runtime(output: Path, *, image: str, proxy: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    complete = output / "complete.json"
    if complete.exists():
        receipt = json.loads(complete.read_text())
        if receipt["image"] != image or receipt["archive_sha256"] != sha256(
            (output / "runtime.tgz").read_bytes()
        ):
            raise ValueError("Frozen Conda runtime changed")
        return
    steps = {
        "bootstrap": (
            "import pathlib,shutil,subprocess,os\n"
            "prefix=pathlib.Path('/job/conda')\n"
            "if prefix.exists(): shutil.rmtree(prefix)\n"
            "subprocess.run(['conda','create','--yes','--override-channels','-c','conda-forge',"
            "'-p',str(prefix),'python=3.12','conda=26.7.2','conda-build','mamba=2.9.0',"
            "'conda-index','pip','wheel','setuptools','numpy'],check=True)\n"
        ),
        "python38": (
            "import subprocess\n"
            "subprocess.run(['/job/conda/bin/conda','create','--yes','--download-only',"
            "'--override-channels','-c','conda-forge','-p','/tmp/python38',"
            "'python=3.8','pip','wheel','setuptools','numpy'],check=True)\n"
        ),
        "python314": (
            "import subprocess\n"
            "subprocess.run(['/job/conda/bin/conda','create','--yes','--download-only',"
            "'--override-channels','-c','conda-forge','-p','/tmp/python314',"
            "'python=3.14','pip','wheel','setuptools','numpy'],check=True)\n"
        ),
        "channel": (
            "import pathlib,shutil,subprocess,tarfile,json\n"
            "root=pathlib.Path('/job')\nchannel=root/'channel'\n"
            "for package in (root/'pkgs').iterdir():\n"
            " if not package.name.endswith(('.conda','.tar.bz2')): continue\n"
            " metadata=root/'pkgs'/package.name.removesuffix('.conda').removesuffix('.tar.bz2')/'info/index.json'\n"
            " if not metadata.exists(): raise ValueError('Conda package metadata is missing: '+package.name)\n"
            " subdir=json.loads(metadata.read_text()).get('subdir','noarch')\n"
            " target=channel/subdir/package.name\n target.parent.mkdir(parents=True,exist_ok=True)\n"
            " if not target.exists(): shutil.copyfile(package,target)\n"
            "(channel/'noarch').mkdir(parents=True,exist_ok=True)\n"
            "subprocess.run(['/job/conda/bin/python','-m','conda_index',str(channel)],check=True)\n"
            "with tarfile.open(root/'runtime.tgz','w:gz') as archive:\n"
            " archive.add(root/'conda',arcname='conda')\n"
            " archive.add(root/'channel',arcname='channel')\n"
        ),
    }
    for step, script in steps.items():
        checkpoint = output / (step + ".json")
        if checkpoint.exists():
            continue
        command = (
            "import os\nos.environ['CONDA_PKGS_DIRS']='/job/pkgs'\n"
            "os.environ['CONDA_REMOTE_CONNECT_TIMEOUT_SECS']='30'\n"
            "os.environ['CONDA_REMOTE_READ_TIMEOUT_SECS']='60'\n" + script
        )
        write_json(output / "status.json", {"phase": step, "state": "preparing", "image": image})
        try:
            result = isolated_package_command(image, proxy, output, ["-c", command], python=True)
        except subprocess.TimeoutExpired as error:
            write_json(
                output / "status.json", {"phase": step, "state": "unresolved", "error": str(error)}
            )
            raise
        (output / (step + ".log")).write_text(result.stdout + result.stderr)
        if result.returncode:
            message = "conda_runtime_preparation_failed:" + step + ":" + result.stderr[-1800:]
            write_json(
                output / "status.json", {"phase": step, "state": "unresolved", "error": message}
            )
            raise RuntimeError(message)
        write_json(checkpoint, {"image": image, "script_sha256": sha256(command)})
    write_json(
        complete, {"image": image, "archive_sha256": sha256((output / "runtime.tgz").read_bytes())}
    )
    write_json(output / "status.json", {"state": "prepared_not_functionally_verified"})
    shutil.rmtree(output / "pkgs", ignore_errors=True)
