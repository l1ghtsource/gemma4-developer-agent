#!/bin/bash
# Run a sandbox command without Docker, approximating the Kaggle container's isolation.
# usage: isolate.sh SANDBOX_ROOT PYTHON_PREFIX COMMAND
#   * /data, /home, /tmp are replaced by empty tmpfs; only SANDBOX_ROOT and the sandbox
#     interpreter (PYTHON_PREFIX) are mounted back at their original paths;
#   * no network (new netns: loopback + a blackholing default route), own pid namespace and /proc;
#   * the command runs as the invoking user's uid (nested user namespace), not as fake root.
#   * SANDBOX_CPUS=2: the command is pinned to one physical core = 2 hyperthreads (Kaggle's sandbox has
#     2 vCPU). Each command takes a free core via flock on /dev/shm/swegemma-cpu-slots/<core> and holds it
#     until its process tree exits, so concurrent sandboxes don't share cores. (A systemd-run CPUQuota scope
#     would be closer to `docker --cpus`, but the user manager dies with the last ssh session: no linger.)
# Needs unprivileged user namespaces (no root, no setuid helpers).
PIN=()
if [ "$SANDBOX_CPUS" = 2 ]; then
  SLOTS=/dev/shm/swegemma-cpu-slots; mkdir -p $SLOTS
  NCORE=$(( $(nproc --all) / 2 ))  # thread siblings are i and i+NCORE on this node
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    for c in $(shuf -i 0-$((NCORE - 1))); do
      if [ -f "$SLOTS/$c" ]; then
        exec {LOCKFD}<"$SLOTS/$c"
      else
        exec {LOCKFD}>"$SLOTS/$c"
      fi
      if flock -n $LOCKFD; then PIN=(taskset -c $c,$((c + NCORE))); break 2; fi
      exec {LOCKFD}>&-
    done
    sleep 1
  done
fi
exec "${PIN[@]}" unshare --user --map-root-user --mount --net --pid --fork --mount-proc /bin/bash -c '
set -e
R=$1; PY=$2; CMD=$3; HUID=$4; HGID=$5; WD=$PWD
mount -t tmpfs tmpfs /mnt
mkdir /mnt/r /mnt/py
mount --rbind "$R" /mnt/r
mount --rbind "$PY" /mnt/py
mount -t tmpfs tmpfs /data
mount -t tmpfs tmpfs /home
mount -t tmpfs tmpfs /tmp
mkdir -p "$R" "$PY"
mount --rbind /mnt/r "$R"
mount --rbind /mnt/py "$PY"
umount -l /mnt
ip link set lo up
# Default route into a dummy device: outgoing packets are dropped, so connects time out
# (requests TestTimeout expects ConnectTimeout to 10.255.255.1, not ENETUNREACH).
ip link add dummy0 type dummy
ip addr add 10.200.0.2/32 dev dummy0
ip link set dummy0 up
ip route add default dev dummy0
cd "$WD"
set +e
exec unshare --user --map-user="$HUID" --map-group="$HGID" /bin/bash -c "$CMD"
' isolate "$1" "$2" "$3" "$(id -u)" "$(id -g)"
