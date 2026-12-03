#!/usr/bin/env bash
# Helper CLI to interface a local Mac workspace / Antigravity instance with a remote
# Hetzner CCX Linux VM for StackRabbit 20-row tablebase + NNUE training (NB and NNB).
#
# Strict bash 3.2 + macOS openrsync (protocol 29) compatible.
# Mac remains the single source of truth for code, docs, git history, and archived data.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

REMOTE_HOST="${TB_REMOTE_HOST:-${NNB_REMOTE_HOST:-hetzner-tb}}"
REMOTE_USER="${TB_REMOTE_USER:-${NNB_REMOTE_USER:-dev}}"
REMOTE_DIR="${TB_REMOTE_DIR:-${NNB_REMOTE_DIR:-StackRabbit}}"
REMOTE_LOGS="${TB_REMOTE_LOGS:-${NNB_REMOTE_LOGS:-logs}}"
DATA_ROOT_REL="experimental/das_tablebase/data"
LOCAL_DATA_ROOT="$REPO_ROOT/$DATA_ROOT_REL"

NNB_SEED_FILES=(
  "l19_nnb/bp5m_pl95_r2.states.bin"
  "l19_nnb/bp5m_pl95_r2.nnb.tb.bin"
  "l19_nnb/bp5m_pl95_r2.nn.bin"
  "l19_nnb/bp5m_pl95_r1.nn.bin"
)

usage() {
  cat <<'EOF'
Usage: remote_tb.sh <command> [args...]

Environment overrides (legacy NNB_REMOTE_* also honored as fallback):
  TB_REMOTE_HOST    SSH config host alias (default: hetzner-tb)
  TB_REMOTE_USER    Remote Linux username (default: dev)
  TB_REMOTE_DIR     Remote repo path under $HOME (default: StackRabbit)
  TB_REMOTE_LOGS    Remote log dir under $HOME (default: logs)

Fresh VM setup:
  setup-host <ip> [ssh_key]    Write/update ~/.ssh/config block for hetzner-tb & clear stale known_hosts
  init-vm <ip> [ssh_key]       Fallback: bootstrap a plain Ubuntu VM over root SSH if cloud-init was omitted
  wait-ready [timeout_sec]     Wait for SSH + cloud-init sentinel, then print remote CPU/RAM/disk
  bootstrap [--no-parity] [--no-seed] [--scope=all|nb|nnb]
                               One-shot fresh VM setup: wait-ready -> sync -> build [-> push-seed -> verify-parity]

Code & build (strict one-way Mac -> VM):
  sync                         Rsync repo code to VM (preserves remote data/ and build/)
  build [--scope=all|nb|nnb] [--no-test] [--compiler=clang++|g++]
                               Parallel -O3 -march=native build of tablebase binaries + unit tests
  verify-parity                Run 200-game deterministic parity & speed benchmark on VM

Data transfer (paths relative to experimental/das_tablebase/data/):
  push-seed                    Push minimal NNB seed bundle under l19_nnb/ (Mac -> VM)
  push <relpath...>            Resumable rsync of specific file(s), e.g. l19/foo.tb.bin (Mac -> VM)
  pull <relpath...>            Resumable rsync of specific file(s), e.g. l19_nnb/bar.nn.bin (VM -> Mac)
  pull-nns [subdir]            Pull all *.nn.bin under data/ (or data/<subdir>/) (VM -> Mac)
  ls-data [subdir]             List checkpoint files & sizes on the VM under data/ (or data/<subdir>/)

Crash-proof tmux remote jobs:
  run <job> <cmd...>           Launch <cmd> inside detached tmux session tb-<job> with log + .rc sentinel
  status [job]                 Show active tmux jobs, CPU/RAM/disk, and recent completion status
  logs <job> [lines]           Tail last N lines (default 60) of ~/logs/<job>.log and show status
  kill <job>                   Terminate tmux session tb-<job>
EOF
}

die() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

validate_job_name() {
  local job="$1"
  if [ -z "$job" ]; then
    die "job name cannot be empty"
  fi
  case "$job" in
    *[!A-Za-z0-9._-]*)
      die "invalid job name '$job' (allowed: A-Za-z0-9._-)"
      ;;
  esac
}

validate_data_relpath() {
  local rel="$1"
  if [ -z "$rel" ]; then
    die "data path cannot be empty"
  fi
  case "$rel" in
    -*|/*|*/|*//*|..|../*|*/..|*/../*|.|./*|*/.|*/./*)
      die "expected clean relative path under $DATA_ROOT_REL (got '$rel')"
      ;;
    *[!A-Za-z0-9._/-]*)
      die "invalid characters in data path '$rel'"
      ;;
  esac
}

ssh_run() {
  ssh -o BatchMode=yes "$REMOTE_HOST" "$@"
}

cmd_setup_host() {
  if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    die "usage: remote_tb.sh setup-host <ip> [ssh_key]"
  fi
  local ip="$1"
  local key_path="${2:-}"

  case "$ip" in
    ""|*[[:space:]]*)
      die "invalid host/IP '$ip'"
      ;;
  esac

  if [ -z "$key_path" ]; then
    if [ -f "$HOME/.ssh/id_ed25519_hetzner" ]; then
      key_path="$HOME/.ssh/id_ed25519_hetzner"
    elif [ -f "$HOME/.ssh/id_ed25519" ]; then
      key_path="$HOME/.ssh/id_ed25519"
    else
      die "no SSH key found; pass one explicitly or run: ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_hetzner -C stackrabbit-hetzner"
    fi
  fi

  # Expand leading ~ if user passed literal tilde.
  case "$key_path" in
    "~"/*) key_path="$HOME/${key_path#~/}" ;;
  esac
  if [ ! -f "$key_path" ]; then
    die "SSH private key not found: $key_path"
  fi

  mkdir -p "$HOME/.ssh"
  chmod 700 "$HOME/.ssh"

  # Close any stale ControlMaster socket and purge stale known_hosts for reused cloud IPs.
  ssh -O exit "$REMOTE_HOST" >/dev/null 2>&1 || true
  if [ -f "$HOME/.ssh/known_hosts" ]; then
    ssh-keygen -R "$ip" >/dev/null 2>&1 || true
  fi

  python3 - "$HOME/.ssh/config" "$REMOTE_HOST" "$ip" "$REMOTE_USER" "$key_path" <<'PY'
import os
import sys
import tempfile

cfg_path, host, ip, user, key_path = sys.argv[1:6]
begin = f"# >>> stackrabbit-tb:{host} >>>"
end = f"# <<< stackrabbit-tb:{host} <<<"
legacy_begin = f"# >>> stackrabbit-nnb:{host} >>>"
legacy_end = f"# <<< stackrabbit-nnb:{host} <<<"
block = "\n".join([
    begin,
    f"Host {host}",
    f"  HostName {ip}",
    f"  User {user}",
    f"  IdentityFile {key_path}",
    "  IdentitiesOnly yes",
    "  ControlMaster auto",
    "  ControlPath ~/.ssh/cm-%r@%h:%p",
    "  ControlPersist 10m",
    "  ServerAliveInterval 30",
    "  ServerAliveCountMax 6",
    end,
])

existing = ""
if os.path.exists(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        existing = f.read()

out_lines = []
inside_end = None
replaced = False
for line in existing.splitlines():
    stripped = line.strip()
    if inside_end is None and stripped in (begin, legacy_begin):
        inside_end = end if stripped == begin else legacy_end
        if not replaced:
            out_lines.append(block)
            replaced = True
        continue
    if inside_end is not None:
        if stripped == inside_end:
            inside_end = None
        continue
    out_lines.append(line)

if inside_end is not None:
    sys.stderr.write(f"Error: unterminated managed block expecting '{inside_end}' in {cfg_path}\n")
    sys.exit(1)

if not replaced:
    if out_lines and out_lines[-1].strip() != "":
        out_lines.append("")
    out_lines.append(block)

content = "\n".join(out_lines).rstrip("\n") + "\n"
fd, tmp_path = tempfile.mkstemp(prefix=".ssh_config.", dir=os.path.dirname(cfg_path))
try:
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_path, cfg_path)
except Exception:
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)
    raise
PY

  printf '[remote-tb] Configured SSH host "%s" -> %s@%s (key: %s)\n' \
    "$REMOTE_HOST" "$REMOTE_USER" "$ip" "$key_path"
}

cmd_init_vm() {
  if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    die "usage: remote_tb.sh init-vm <ip> [ssh_key]"
  fi
  local ip="$1"
  local key_path="${2:-}"

  case "$ip" in
    ""|*[[:space:]]*) die "invalid host/IP '$ip'" ;;
  esac
  case "$REMOTE_USER" in
    ""|*[!a-z0-9_-]*) die "invalid REMOTE_USER '$REMOTE_USER'" ;;
  esac

  if [ -z "$key_path" ]; then
    if [ -f "$HOME/.ssh/id_ed25519_hetzner" ]; then
      key_path="$HOME/.ssh/id_ed25519_hetzner"
    elif [ -f "$HOME/.ssh/id_ed25519" ]; then
      key_path="$HOME/.ssh/id_ed25519"
    else
      die "no SSH key found; pass one explicitly"
    fi
  fi
  case "$key_path" in
    "~"/*) key_path="$HOME/${key_path#~/}" ;;
  esac
  if [ ! -f "$key_path" ]; then
    die "SSH private key not found: $key_path"
  fi

  # Clear stale known_hosts / ControlMaster before connecting as root.
  cmd_setup_host "$ip" "$key_path"

  printf '[remote-tb] Running fallback cloud-init setup on root@%s (user=%s)...\n' \
    "$ip" "$REMOTE_USER"

  ssh -i "$key_path" \
    -o IdentitiesOnly=yes \
    -o BatchMode=yes \
    -o ConnectTimeout=15 \
    -o StrictHostKeyChecking=accept-new \
    -o ControlMaster=no \
    "root@${ip}" "bash -s -- '$REMOTE_USER'" <<'EOF'
set -euo pipefail
TARGET_USER="$1"
export DEBIAN_FRONTEND=noninteractive

# Wait briefly if unattended-upgrades or initial cloud-init holds dpkg lock.
for _ in $(seq 1 30); do
  if ! fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

apt-get update -qq
apt-get install -y -qq \
  build-essential clang g++ clang-format make git tmux rsync zstd \
  htop jq python3 nodejs npm ufw ca-certificates

if ! id -u "$TARGET_USER" >/dev/null 2>&1; then
  useradd -m -s /bin/bash -G sudo "$TARGET_USER"
fi

SUDOERS_TMP="/etc/sudoers.d/.90-tb-${TARGET_USER}.tmp"
SUDOERS_DST="/etc/sudoers.d/90-tb-${TARGET_USER}"
printf '%s ALL=(ALL) NOPASSWD:ALL\n' "$TARGET_USER" > "$SUDOERS_TMP"
chmod 440 "$SUDOERS_TMP"
visudo -cf "$SUDOERS_TMP" >/dev/null
mv "$SUDOERS_TMP" "$SUDOERS_DST"

cat > /etc/ssh/sshd_config.d/10-tb-hardening.conf <<'SSHD'
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin prohibit-password
SSHD
chmod 644 /etc/ssh/sshd_config.d/10-tb-hardening.conf

USER_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"
install -d -m 700 -o "$TARGET_USER" -g "$TARGET_USER" "$USER_HOME/.ssh"
if [ -s /root/.ssh/authorized_keys ]; then
  cp /root/.ssh/authorized_keys "$USER_HOME/.ssh/authorized_keys"
elif [ -s /home/ubuntu/.ssh/authorized_keys ]; then
  cp /home/ubuntu/.ssh/authorized_keys "$USER_HOME/.ssh/authorized_keys"
fi
if [ -s "$USER_HOME/.ssh/authorized_keys" ]; then
  chown "$TARGET_USER:$TARGET_USER" "$USER_HOME/.ssh/authorized_keys"
  chmod 600 "$USER_HOME/.ssh/authorized_keys"
fi

mkdir -p \
  "$USER_HOME/StackRabbit/build" \
  "$USER_HOME/StackRabbit/experimental/das_tablebase/data/l18" \
  "$USER_HOME/StackRabbit/experimental/das_tablebase/data/l19" \
  "$USER_HOME/StackRabbit/experimental/das_tablebase/data/fh" \
  "$USER_HOME/StackRabbit/experimental/das_tablebase/data/l19_nnb" \
  "$USER_HOME/logs"
chown -R "$TARGET_USER:$TARGET_USER" "$USER_HOME/StackRabbit" "$USER_HOME/logs"

ufw default deny incoming >/dev/null
ufw default allow outgoing >/dev/null
ufw allow 22/tcp >/dev/null
ufw --force enable >/dev/null
if sshd -t; then
  systemctl reload ssh || systemctl reload sshd || true
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$USER_HOME/.tb_cloud_init_done"
chown "$TARGET_USER:$TARGET_USER" "$USER_HOME/.tb_cloud_init_done"
echo "[init-vm] Completed package install, user setup, firewall, and sentinel."
EOF

  printf '[remote-tb] init-vm finished for %s. Next: remote_tb.sh bootstrap\n' "$REMOTE_HOST"
}

cmd_wait_ready() {
  local timeout="${1:-240}"
  case "$timeout" in
    *[!0-9]*|"") die "invalid timeout '$timeout'" ;;
  esac

  local start_ts
  start_ts="$(date +%s)"
  local state="ssh"

  printf '[remote-tb] Waiting for %s (SSH + cloud-init sentinel, timeout %ss)...\n' \
    "$REMOTE_HOST" "$timeout"

  while true; do
    local out=""
    if out="$(ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new \
        "$REMOTE_HOST" 'if [ -f "$HOME/.tb_cloud_init_done" ] || [ -f "$HOME/.nnb_cloud_init_done" ]; then echo READY; else echo INIT; fi' 2>/dev/null)"; then
      if [ "$out" = "READY" ]; then
        break
      fi
      if [ "$state" != "init" ]; then
        printf '[remote-tb] SSH is up; waiting for cloud-init package install to finish...\n'
        state="init"
      fi
    fi

    local now elapsed
    now="$(date +%s)"
    elapsed=$((now - start_ts))
    if [ "$elapsed" -ge "$timeout" ]; then
      die "timed out after ${timeout}s waiting for $REMOTE_HOST (last state: $state)"
    fi
    sleep 5
  done

  printf '[remote-tb] %s is ready!\n' "$REMOTE_HOST"
  ssh_run '
    echo "  Host:     $(hostname) ($(uname -m))"
    echo "  CPU:      $(nproc) vCPUs | $(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2- | xargs)"
    echo "  SIMD:     $(grep -m1 "^flags" /proc/cpuinfo | grep -oE "avx512f|avx2|fma" | sort -u | tr "\n" " ")"
    echo "  Compiler: $(clang++ --version | head -n 1)"
    echo "  Memory:   $(free -h | awk "/^Mem:/ {print \$2 \" total, \" \$7 \" avail\"}")"
    echo "  Disk (~): $(df -h "$HOME" | awk "NR==2 {print \$4 \" free / \" \$2 \" total\"}")"
  '
}

cmd_sync() {
  printf '[remote-tb] Syncing code (%s -> %s:~/%s)...\n' "$REPO_ROOT" "$REMOTE_HOST" "$REMOTE_DIR"
  ssh_run "mkdir -p \"\$HOME/$REMOTE_DIR/$DATA_ROOT_REL\" \"\$HOME/$REMOTE_DIR/build\" \"\$HOME/$REMOTE_LOGS\""

  # openrsync-compatible excludes: excluded paths are also protected from --delete on receiver.
  rsync -avh --delete \
    --exclude '/.git/' \
    --exclude '/build/' \
    --exclude '/node_modules/' \
    --exclude '/experimental/das_tablebase/data/' \
    --exclude '/experimental/tablebase/data/' \
    --exclude '.DS_Store' \
    --exclude '*.o' \
    --exclude 'compiledWasmRabbit.*' \
    "$REPO_ROOT/" "$REMOTE_HOST:$REMOTE_DIR/"
}

cmd_build() {
  local run_tests=1
  local compiler="clang++"
  local scope="all"
  while [ $# -gt 0 ]; do
    case "$1" in
      --no-test) run_tests=0 ;;
      --compiler=clang++|--compiler=g++) compiler="${1#--compiler=}" ;;
      --scope=all|--scope=nb|--scope=nnb) scope="${1#--scope=}" ;;
      *) die "unknown build option '$1' (expected --scope=all|nb|nnb, --no-test, or --compiler=clang++|g++)" ;;
    esac
    shift
  done

  printf '[remote-tb] Building scope=%s binaries on %s (%s -O3 -march=native)...\n' \
    "$scope" "$REMOTE_HOST" "$compiler"
  ssh_run "bash -s -- '$REMOTE_DIR' '$compiler' '$run_tests' '$scope'" <<'REMOTE_EOF'
set -euo pipefail
remote_dir="$1"
compiler="$2"
run_tests="$3"
scope="$4"
cd "$HOME/$remote_dir"
mkdir -p build

specs=()
if [ "$scope" = "all" ] || [ "$scope" = "nb" ]; then
  specs+=(
    "experimental/das_tablebase/generate_20row.cpp:build/generate_20row"
    "experimental/das_tablebase/solve_20row.cpp:build/solve_20row"
    "experimental/das_tablebase/solve_rt_20row.cpp:build/solve_rt_20row"
    "experimental/das_tablebase/solve_fh_20row.cpp:build/solve_fh_20row"
    "experimental/das_tablebase/train_nn_20row.cpp:build/train_nn_20row"
    "experimental/das_tablebase/benchmark_20row.cpp:build/benchmark_20row"
    "experimental/das_tablebase/inspector_server.cpp:build/das_inspector"
    "experimental/das_tablebase/das_tb_test.cpp:build/das_tb_test"
  )
fi
if [ "$scope" = "all" ] || [ "$scope" = "nnb" ]; then
  specs+=(
    "experimental/das_tablebase/nnb/generate_nnb_20row.cpp:build/generate_nnb_20row"
    "experimental/das_tablebase/nnb/solve_nnb_20row.cpp:build/solve_nnb_20row"
    "experimental/das_tablebase/nnb/train_nn_nnb_20row.cpp:build/train_nn_nnb_20row"
    "experimental/das_tablebase/nnb/benchmark_nnb_20row.cpp:build/benchmark_nnb_20row"
    "experimental/das_tablebase/nnb/dig_benchmark_nnb_20row.cpp:build/dig_benchmark_nnb_20row"
    "experimental/das_tablebase/nnb/harvest_dig_teacher_nnb_20row.cpp:build/harvest_dig_teacher_nnb_20row"
    "experimental/das_tablebase/nnb/nnb_tb_test.cpp:build/nnb_tb_test"
  )
fi

max_jobs="$(nproc)"
if [ "$max_jobs" -lt 1 ]; then
  max_jobs=1
fi
echo "[remote-tb] Compiling ${#specs[@]} binaries (scope=$scope, -j$max_jobs)..."
printf '%s\0' "${specs[@]}" | xargs -0 -n1 -P "$max_jobs" bash -c '
  set -euo pipefail
  compiler="$1"
  spec="$2"
  src="${spec%%:*}"
  out="${spec##*:}"
  if ! "$compiler" -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. "$src" -o "$out"; then
    echo "Build failed: $out" >&2
    exit 1
  fi
' _ "$compiler"
echo "[remote-tb] All ${#specs[@]} binaries (scope=$scope) built cleanly."

if [ "$run_tests" -eq 1 ]; then
  if [ "$scope" = "all" ] || [ "$scope" = "nb" ]; then
    ./build/das_tb_test
  fi
  if [ "$scope" = "all" ] || [ "$scope" = "nnb" ]; then
    ./build/nnb_tb_test
  fi
fi
REMOTE_EOF
}

cmd_push() {
  if [ $# -lt 1 ]; then
    die "usage: remote_tb.sh push <relpath...>"
  fi
  local rel
  local dirs=()
  for rel in "$@"; do
    validate_data_relpath "$rel"
    local full="$LOCAL_DATA_ROOT/$rel"
    if [ ! -f "$full" ]; then
      die "local file not found: $full"
    fi
    local dir_part
    dir_part="$(dirname -- "$rel")"
    local seen=0
    local d
    for d in "${dirs[@]+"${dirs[@]}"}"; do
      if [ "$d" = "$dir_part" ]; then
        seen=1
        break
      fi
    done
    if [ "$seen" -eq 0 ]; then
      dirs+=("$dir_part")
    fi
  done

  # Create all unique remote parent directories in one SSH call, then batch rsync per directory.
  local mkdir_args=""
  local d
  for d in "${dirs[@]}"; do
    if [ "$d" = "." ]; then
      mkdir_args="$mkdir_args \"\$HOME/$REMOTE_DIR/$DATA_ROOT_REL\""
    else
      mkdir_args="$mkdir_args \"\$HOME/$REMOTE_DIR/$DATA_ROOT_REL/$d\""
    fi
  done
  ssh_run "mkdir -p$mkdir_args"

  for d in "${dirs[@]}"; do
    local srcs=()
    for rel in "$@"; do
      if [ "$(dirname -- "$rel")" = "$d" ]; then
        srcs+=("$LOCAL_DATA_ROOT/$rel")
      fi
    done
    if [ "$d" = "." ]; then
      rsync -avh --partial --progress "${srcs[@]}" "$REMOTE_HOST:$REMOTE_DIR/$DATA_ROOT_REL/"
    else
      rsync -avh --partial --progress "${srcs[@]}" "$REMOTE_HOST:$REMOTE_DIR/$DATA_ROOT_REL/$d/"
    fi
  done
}

cmd_push_seed() {
  printf '[remote-tb] Pushing NNB minimal seed bundle under l19_nnb/...\n'
  cmd_push "${NNB_SEED_FILES[@]}"
}

cmd_pull() {
  if [ $# -lt 1 ]; then
    die "usage: remote_tb.sh pull <relpath...>"
  fi
  local rel
  for rel in "$@"; do
    validate_data_relpath "$rel"
    local dst_dir
    dst_dir="$(dirname "$LOCAL_DATA_ROOT/$rel")"
    mkdir -p "$dst_dir"
    rsync -avh --partial --progress \
      "$REMOTE_HOST:$REMOTE_DIR/$DATA_ROOT_REL/$rel" \
      "$LOCAL_DATA_ROOT/$rel"
  done
}

cmd_pull_nns() {
  if [ $# -gt 1 ]; then
    die "usage: remote_tb.sh pull-nns [subdir]"
  fi
  local subdir="${1:-}"
  if [ -n "$subdir" ]; then
    validate_data_relpath "$subdir"
    mkdir -p "$LOCAL_DATA_ROOT/$subdir"
    printf '[remote-tb] Pulling *.nn.bin from %s/%s (%s -> local)...\n' \
      "$DATA_ROOT_REL" "$subdir" "$REMOTE_HOST"
    rsync -avh --partial --progress \
      --include='*.nn.bin' \
      --exclude='*' \
      "$REMOTE_HOST:$REMOTE_DIR/$DATA_ROOT_REL/$subdir/" \
      "$LOCAL_DATA_ROOT/$subdir/"
  else
    mkdir -p "$LOCAL_DATA_ROOT"
    printf '[remote-tb] Pulling all *.nn.bin under %s (%s -> local)...\n' \
      "$DATA_ROOT_REL" "$REMOTE_HOST"
    rsync -avh --partial --progress \
      --include='*/' \
      --include='*.nn.bin' \
      --exclude='*' \
      "$REMOTE_HOST:$REMOTE_DIR/$DATA_ROOT_REL/" \
      "$LOCAL_DATA_ROOT/"
  fi
}

cmd_ls_data() {
  if [ $# -gt 1 ]; then
    die "usage: remote_tb.sh ls-data [subdir]"
  fi
  local subdir="${1:-}"
  if [ -n "$subdir" ]; then
    validate_data_relpath "$subdir"
    ssh_run "ls -lh \"\$HOME/$REMOTE_DIR/$DATA_ROOT_REL/$subdir\" && du -sh \"\$HOME/$REMOTE_DIR/$DATA_ROOT_REL/$subdir\""
  else
    ssh_run "find \"\$HOME/$REMOTE_DIR/$DATA_ROOT_REL\" -maxdepth 2 -ls && du -sh \"\$HOME/$REMOTE_DIR/$DATA_ROOT_REL\""
  fi
}

cmd_run() {
  if [ $# -lt 2 ]; then
    die "usage: remote_tb.sh run <job_name> <command...>"
  fi
  local job="$1"
  shift
  validate_job_name "$job"
  local user_cmd="$*"
  local session="tb-$job"

  # Check that neither current nor legacy session is already running.
  if ssh_run "tmux has-session -t '=$session' 2>/dev/null || tmux has-session -t '=nnb-$job' 2>/dev/null"; then
    die "tmux session for job '$job' is already running on $REMOTE_HOST (use 'status $job' or 'kill $job')"
  fi

  # Upload payload verbatim to <job>.cmd.sh (zero local expansion / nested quoting hazards).
  printf '%s\n' "$user_cmd" | ssh_run \
    "mkdir -p \"\$HOME/$REMOTE_LOGS\" && rm -f \"\$HOME/$REMOTE_LOGS/$job.rc\" && cat > \"\$HOME/$REMOTE_LOGS/$job.cmd.sh\" && chmod +x \"\$HOME/$REMOTE_LOGS/$job.cmd.sh\""

  # Upload static runner wrapper and launch it inside detached tmux.
  ssh_run "cat > \"\$HOME/$REMOTE_LOGS/$job.sh\" && chmod +x \"\$HOME/$REMOTE_LOGS/$job.sh\"" <<'RUNNER_EOF'
#!/usr/bin/env bash
set -uo pipefail
remote_dir="$1"
remote_logs="$2"
job="$3"
cd "$HOME/$remote_dir"
LOG_FILE="$HOME/$remote_logs/$job.log"
CMD_FILE="$HOME/$remote_logs/$job.cmd.sh"
RC_FILE="$HOME/$remote_logs/$job.rc"
{
  echo "=== [tb-job:$job] START $(date -u +"%Y-%m-%dT%H:%M:%SZ") ==="
  printf '=== CMD: '
  cat "$CMD_FILE"
} | tee "$LOG_FILE"
set +e
bash -eo pipefail "$CMD_FILE" 2>&1 | tee -a "$LOG_FILE"
rc=${PIPESTATUS[0]}
set -e
{
  echo "=== [tb-job:$job] END $(date -u +"%Y-%m-%dT%H:%M:%SZ") rc=$rc ==="
} | tee -a "$LOG_FILE"
printf '%s\n' "$rc" > "$RC_FILE.tmp"
mv "$RC_FILE.tmp" "$RC_FILE"
exit "$rc"
RUNNER_EOF

  ssh_run "tmux new-session -d -s '$session' \"bash \$HOME/$REMOTE_LOGS/$job.sh '$REMOTE_DIR' '$REMOTE_LOGS' '$job'\""
  printf '[remote-tb] Started remote tmux job "%s" (session: %s)\n' "$job" "$session"
  printf '  Monitor: %s logs %s\n' "$0" "$job"
  printf '  Status:  %s status %s\n' "$0" "$job"
}

cmd_status() {
  local job="${1:-}"
  if [ -n "$job" ]; then
    validate_job_name "$job"
    ssh_run "bash -s -- '$REMOTE_LOGS' '$job'" <<'REMOTE_EOF'
set -euo pipefail
logs_dir="$HOME/$1"
job="$2"
if tmux has-session -t "=tb-$job" 2>/dev/null; then
  echo "[status] $job: RUNNING (tmux session tb-$job)"
elif tmux has-session -t "=nnb-$job" 2>/dev/null; then
  echo "[status] $job: RUNNING (tmux session nnb-$job)"
elif [ -f "$logs_dir/$job.rc" ]; then
  rc="$(cat "$logs_dir/$job.rc")"
  echo "[status] $job: FINISHED (rc=$rc)"
else
  echo "[status] $job: NOT FOUND"
fi
if [ -f "$logs_dir/$job.log" ]; then
  echo "--- last 40 lines of $logs_dir/$job.log ---"
  tail -n 40 "$logs_dir/$job.log"
fi
REMOTE_EOF
    return
  fi

  ssh_run "bash -s -- '$REMOTE_LOGS'" <<'REMOTE_EOF'
set -euo pipefail
logs_dir="$HOME/$1"
echo "=== Remote System ($HOSTNAME) ==="
uptime
free -h | awk 'NR<=2 {print}'
df -h "$HOME" | awk 'NR<=2 {print}'
echo ""
echo "=== Active tmux Sessions ==="
tmux ls 2>/dev/null || echo "(none)"
echo ""
echo "=== Recent Job Results ==="
if [ -d "$logs_dir" ]; then
  found=0
  for f in "$logs_dir"/*.log; do
    [ -e "$f" ] || continue
    found=1
    base="$(basename "$f" .log)"
    if tmux has-session -t "=tb-$base" 2>/dev/null || tmux has-session -t "=nnb-$base" 2>/dev/null; then
      st="RUNNING"
    elif [ -f "$logs_dir/$base.rc" ]; then
      st="EXITED($(cat "$logs_dir/$base.rc"))"
    else
      st="STOPPED(no rc)"
    fi
    printf '  %-28s %-14s %s\n' "$base" "$st" "$(date -r "$f" -u +"%Y-%m-%d %H:%M:%SZ")"
  done
  [ "$found" -eq 1 ] || echo "(none)"
fi
REMOTE_EOF
}

cmd_logs() {
  if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    die "usage: remote_tb.sh logs <job_name> [lines]"
  fi
  local job="$1"
  local lines="${2:-60}"
  validate_job_name "$job"
  case "$lines" in
    *[!0-9]*|"") die "invalid line count '$lines'" ;;
  esac

  ssh_run "bash -s -- '$REMOTE_LOGS' '$job' '$lines'" <<'REMOTE_EOF'
set -euo pipefail
logs_dir="$HOME/$1"
job="$2"
lines="$3"
if tmux has-session -t "=tb-$job" 2>/dev/null || tmux has-session -t "=nnb-$job" 2>/dev/null; then
  echo "[logs] $job: RUNNING"
elif [ -f "$logs_dir/$job.rc" ]; then
  echo "[logs] $job: FINISHED (rc=$(cat "$logs_dir/$job.rc"))"
else
  echo "[logs] $job: NOT RUNNING (no rc file)"
fi
if [ -f "$logs_dir/$job.log" ]; then
  tail -n "$lines" "$logs_dir/$job.log"
else
  echo "Log file not found: $logs_dir/$job.log" >&2
  exit 1
fi
REMOTE_EOF
}

cmd_kill() {
  if [ $# -ne 1 ]; then
    die "usage: remote_tb.sh kill <job_name>"
  fi
  local job="$1"
  validate_job_name "$job"
  local session="tb-$job"
  if ssh_run "tmux has-session -t '=$session' 2>/dev/null"; then
    ssh_run "tmux send-keys -t '=$session' C-c && sleep 1 && tmux kill-session -t '=$session' 2>/dev/null || true"
    printf '[remote-tb] Killed tmux session "%s"\n' "$session"
  elif ssh_run "tmux has-session -t '=nnb-$job' 2>/dev/null"; then
    ssh_run "tmux send-keys -t '=nnb-$job' C-c && sleep 1 && tmux kill-session -t '=nnb-$job' 2>/dev/null || true"
    printf '[remote-tb] Killed legacy tmux session "nnb-%s"\n' "$job"
  else
    printf '[remote-tb] Session "%s" is not running.\n' "$session"
  fi
}

cmd_verify_parity() {
  printf '[remote-tb] Running 200-game deterministic parity & speed check on %s...\n' "$REMOTE_HOST"
  ssh_run "cd \"\$HOME/$REMOTE_DIR\" && ./build/benchmark_nnb_20row \
    --agent=tbnn-nnb \
    --rng=nes \
    --tb=$DATA_ROOT_REL/l19_nnb/bp5m_pl95_r2.nnb.tb.bin \
    --nn=$DATA_ROOT_REL/l19_nnb/bp5m_pl95_r1.nn.bin \
    --games=200 \
    --max-lines=100 \
    --seed=30000000 \
    --out-margin=0.05 \
    --allout-ply2-top-k=all"
}

cmd_bootstrap() {
  local run_parity=1
  local push_seed=1
  local scope="all"
  while [ $# -gt 0 ]; do
    case "$1" in
      --no-parity) run_parity=0 ;;
      --no-seed) push_seed=0 ;;
      --scope=all|--scope=nb|--scope=nnb) scope="${1#--scope=}" ;;
      *) die "unknown bootstrap option '$1'" ;;
    esac
    shift
  done

  cmd_wait_ready
  cmd_sync
  cmd_build "--scope=$scope"
  if [ "$push_seed" -eq 1 ] && [ "$scope" != "nb" ]; then
    cmd_push_seed
    if [ "$run_parity" -eq 1 ]; then
      cmd_verify_parity
    fi
  fi
  printf '[remote-tb] Bootstrap complete — %s is ready!\n' "$REMOTE_HOST"
}

main() {
  if [ $# -lt 1 ]; then
    usage
    exit 1
  fi
  local cmd="$1"
  shift
  case "$cmd" in
    -h|--help|help) usage ;;
    setup-host)     cmd_setup_host "$@" ;;
    init-vm)        cmd_init_vm "$@" ;;
    wait-ready)     cmd_wait_ready "$@" ;;
    sync)           cmd_sync "$@" ;;
    build)          cmd_build "$@" ;;
    push-seed)      cmd_push_seed "$@" ;;
    push)           cmd_push "$@" ;;
    pull)           cmd_pull "$@" ;;
    pull-nns)       cmd_pull_nns "$@" ;;
    ls-data)        cmd_ls_data "$@" ;;
    run)            cmd_run "$@" ;;
    status)         cmd_status "$@" ;;
    logs)           cmd_logs "$@" ;;
    kill)           cmd_kill "$@" ;;
    verify-parity)  cmd_verify_parity "$@" ;;
    bootstrap)      cmd_bootstrap "$@" ;;
    *)              die "unknown command '$cmd' (run with --help)" ;;
  esac
}

main "$@"
