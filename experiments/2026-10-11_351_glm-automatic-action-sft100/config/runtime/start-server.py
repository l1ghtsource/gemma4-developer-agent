import json
import os
import subprocess
from pathlib import Path

base = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
diag = base / ".runtime/diagnostics/teacher-factory/20261011/scalable-v6"
diag = diag / "server-v2"
diag.mkdir(exist_ok=False)
assert not (diag / "server.json").exists(), "Server was already launched"
rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
for row in rows.splitlines():
    index, used = [int(x.strip()) for x in row.split(",")]
    if index in [4, 5, 6, 7]:
        assert used == 0, row
env = os.environ | {"OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "NUMEXPR_NUM_THREADS":"1", "TOKENIZERS_PARALLELISM":"false", "RAYON_NUM_THREADS":"8", "GPUS":"4,5,6,7", "TP":"4", "PORT":"9590", "MAX_LEN":"131072", "MAX_SEQS":"16", "EFFORT":"max", "MEM_UTIL":"0.90", "TORCH_EXTENSIONS_DIR": str(diag / "torch-extensions"), "TRITON_CACHE_DIR": str(diag / "triton-cache")}
script = base / ".runtime/diagnostics/teacher-factory/20261010/serve_glm53_flash_owned.sh"
with (diag / "server.log").open("w") as log:
    child = subprocess.Popen(["bash", str(script)], cwd=base, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(diag / "server.json").write_text(json.dumps({"pid":child.pid,"port":9590,"gpus":[4,5,6,7],"purpose":"User-authorized scalable automated SFT factory v6", "context":131072,"max_seqs":16, "cpu_thread_limits":{"OMP":1,"OPENBLAS":1,"MKL":1,"NUMEXPR":1,"RAYON":8}, "prior_server_pid":980711})+"\n")
print(child.pid)
