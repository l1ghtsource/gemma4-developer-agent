import json
import os
import subprocess
from pathlib import Path

base = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
root = base / ".runtime/docker-v7"
assert not root.exists(), "Do not duplicate the owned daemon"
root.mkdir(mode=0o700)
main = ["docker", "--host", "unix:///var/run/docker.sock"]
old = json.loads(subprocess.check_output(main + ["inspect", "a67fc5cbbd7a402bc8b032208b8456fbfed4712397facf7fa4ff1f62e622fe80"], text=True))[0]
image = old["Image"]
cmd = main + ["run", "-d", "--pull=never", "--init", "--cgroupns=host", "--privileged", "--pids-limit=8192", "--name", "gemma4-teacher-native-v7", "--label", "gemma4.teacher.daemon.owner=scalable-v6", "--network=none", "-e", "GOMAXPROCS=4", "-e", "PATH=/opt/docker/bin:/usr/local/bin:/usr/bin:/bin", "-v", str(root)+":"+str(root), "-v", "/data/projects/ryzhichkin/gemma4-miner/private-docker/bin:/opt/docker/bin:ro"]
for mount in old["Mounts"]:
    if mount["Source"].startswith("/lib/"):
        cmd += ["-v", mount["Source"]+":"+mount["Destination"]+":ro"]
cmd += [image, "dockerd", "--data-root="+str(root/"data"), "--exec-root=/tmp/gemma4-teacher-native-v7", "--host=unix://"+str(root/"docker.sock"), "--group=0", "--storage-driver=overlay2", "--iptables=false", "--ip6tables=false", "--ip-forward=false", "--bridge=none", "--userland-proxy=false"]
result = subprocess.run(cmd, text=True, capture_output=True, check=True)
record = {"container_id":result.stdout.strip(), "image":image, "command":cmd, "docker_host":"unix://"+str(root/"docker.sock"), "pids_limit":8192, "init":True, "data_on_data_filesystem":True, "socket_owner_uid":os.getuid(), "socket_owner_gid":os.getgid(), "purpose":"Owned offline native task daemon; preserve foreign services and data"}
(root/"registration.json").write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps(record))
