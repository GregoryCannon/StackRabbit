# Remote Cloud VM Compute Guide (Hetzner CCX)

Runbook for driving ephemeral **Hetzner Cloud CCX** Linux VMs from a local macOS workstation / Antigravity session for StackRabbit 20-row tablebase + NNUE training (both Next-Box and No-Next-Box).

Companion scripts:

- [hetzner_cloud_init.yaml](../experimental/das_tablebase/hetzner_cloud_init.yaml) — Ubuntu 24.04/26.04 LTS cloud-init bootstrap (toolchain, `dev` user, SSH hardening, `ufw`).
- [remote_tb.sh](../experimental/das_tablebase/remote_tb.sh) — macOS `bash 3.2` + `openrsync` orchestration CLI (SSH config, code sync, parallel builds, `tmux` jobs, resumable data sync).

---

## 1. Architecture & Operating Rules

1. **Always use the Section 5 `remote_tb.sh` commands:** All remote VM operations — host setup, code sync, compilation, data transfers, and launching/monitoring/killing jobs — **must** go through the commands in [Section 5](#5-day-to-day-orchestration-reference-remote_tbsh). Never improvise ad-hoc raw `ssh`, `rsync`, or `tmux` commands for routine workflow steps (if a recurring need isn't covered, add a subcommand to `remote_tb.sh` rather than bypassing it).
2. **Mac is the single source of truth:** All code edits, code reviews, plan/retrospective doc updates, Git commits, and archived checkpoints live on the Mac. Never hand-edit C++ files directly on the VM (strict one-way **Mac → VM** code flow prevents drift).
3. **Ephemeral burst compute (~90s spin-up):** Spin up a CCX VM for an active training sprint, keep intermediate checkpoints on the VM's local NVMe, pull only logs + `.nn.bin` + final champion checkpoints back to Mac, and **delete** the VM when idle.
4. **Crash-proof remote jobs (`tmux`):** Never run long solves in a bare foreground SSH command. Launch every training/benchmark chain via `remote_tb.sh run <job> "<cmd>"` so your Mac can sleep, close its lid, or switch networks without interrupting remote work.

---

## 2. Server Selection & Billing

Pure multi-threaded CPU workload (`-O3 -march=native` on AMD EPYC measured `~1.1×` faster per core than Apple Silicon; no GPU needed).

- **Location:** **Helsinki (`hel`)** (lowest hourly rate).
- **Recommended tiers:** **`CCX33`** (`8` vCPU / `32 GB` RAM — fits `15M–20M` in RAM), **`CCX43`** (`16` vCPU / `64 GB` — `~2.2×` Mac speed, fits `30M+` in RAM), or **`CCX53`** (`32` vCPU / `128 GB` — `~4.4×` Mac speed for burst sprints). Use `CCX13` only for cheap setup smoke tests.
- **Stop billing = Delete server:** Powering off a CCX VM still bills hourly; always **delete** the VM after pulling final checkpoints back to Mac.
- **Limitations:** Due to new account restrictions, the user is unable to provision machines more powerful than CCX43. As tempting as it may be to propose using a CCX53, it is an unviable workflow.

---

## 3. One-Time Mac Setup

1. Generate a dedicated Hetzner SSH keypair (if not already present):
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_hetzner -C "stackrabbit-hetzner"
   ```
2. Copy the single-line OpenSSH **public** key cleanly to clipboard and upload it in Hetzner Cloud Console → **SSH Keys** (check **Set as default key**):
   ```bash
   pbcopy < ~/.ssh/id_ed25519_hetzner.pub
   ```

---

## 4. Fresh VM Bring-Up (~90 Seconds)

1. **Create server in Hetzner Cloud Console:**
   - **Location:** `Helsinki`
   - **Type:** `CCX33` / `CCX43` / `CCX53` (or `CCX13` for smoke tests)
   - **Image:** `Ubuntu 24.04` or `Ubuntu 26.04 LTS` (`x86_64`)
   - **Networking:** `IPv4` + `IPv6`
   - **SSH keys:** Select your uploaded `stackrabbit-hetzner` key
   - **Cloud config:** Paste the entire contents of [hetzner_cloud_init.yaml](../experimental/das_tablebase/hetzner_cloud_init.yaml)
   - **Leave unchecked:** Volumes, Firewalls (`cloud-init` enables SSH-only `ufw`), Backups, Placement groups, Labels
2. **Bootstrap from Mac** once Hetzner assigns the IPv4 address:
   ```bash
   ./experimental/das_tablebase/remote_tb.sh setup-host <VM_IP> ~/.ssh/id_ed25519_hetzner
   ./experimental/das_tablebase/remote_tb.sh bootstrap
   ```

   - `setup-host` updates a managed `Host hetzner-tb` block in `~/.ssh/config` (with `ControlMaster` multiplexing + keepalives, replacing any legacy `stackrabbit-nnb` block) and clears any stale `known_hosts` entry or control socket for reused cloud IPs.
   - _(Forgot Cloud config?)_ Run `./experimental/das_tablebase/remote_tb.sh init-vm <VM_IP> ~/.ssh/id_ed25519_hetzner` first instead of deleting the VM — it installs the identical toolchain, `dev` user, firewall, and sentinel over `root` SSH, then proceed straight to `bootstrap`.
   - `bootstrap` runs `wait-ready` → `sync` → `build` (parallel `clang++ -O3 -march=native` of all 10 unified binaries — 9 tools + `das_tb_test` — and runs `das_tb_test`) → optional `push-seed` → `verify-parity`. Pass `--no-seed` (skips both `push-seed` and `verify-parity`) or `--no-parity` when starting a pure Next-Box sprint.
3. Interactive shell anytime:
   ```bash
   ssh hetzner-tb
   ```

---

## 5. Day-to-Day Orchestration Reference (`remote_tb.sh`)

This section is the command reference for [remote_tb.sh](../experimental/das_tablebase/remote_tb.sh), which acts as the single interface between your Mac (or an Antigravity agent) and the remote VM. Rather than hand-typing raw `ssh`, `rsync`, `clang++`, and `tmux` commands every turn, routing all remote actions through this wrapper prevents the usual remote-compute footguns: accidentally deleting remote checkpoints during code syncs, killing a multi-hour solve when SSH drops or your Mac sleeps, mangling nested quotes over SSH, or fighting stale host keys and macOS `openrsync` quirks whenever you spin up a fresh VM.

Environment overrides (optional; legacy `NNB_REMOTE_*` variables also honored as fallback): `TB_REMOTE_HOST` (default `hetzner-tb`), `TB_REMOTE_USER` (`dev`), `TB_REMOTE_DIR` (`StackRabbit`), `TB_REMOTE_LOGS` (`logs`).

| Command                                       | Behavior                                                                                                                                                     |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `setup-host <ip> [key]`                       | Point `~/.ssh/config` `hetzner-tb` at a fresh VM IP; replace any legacy `stackrabbit-nnb` block; clear stale `known_hosts` / socket                          |
| `init-vm <ip> [key]`                          | Fallback: bootstrap a plain Ubuntu VM over `root` SSH if `hetzner_cloud_init.yaml` was omitted at creation (installs toolchain, `dev` user, `ufw`, sentinel) |
| `wait-ready [timeout]`                        | Wait for SSH + `~/.tb_cloud_init_done` (or legacy `~/.nnb_cloud_init_done`) sentinel; print CPU, SIMD flags, compiler, RAM, NVMe                             |
| `bootstrap [--no-parity] [--no-seed]`         | One-shot fresh VM setup: `wait-ready` → `sync` → `build` [→ `push-seed` → `verify-parity`] (`--no-seed` skips both `push-seed` and `verify-parity`)          |
| `sync`                                        | One-way `rsync --delete` (Mac → VM), excluding & preserving remote `build/` and `*/data/`                                                                    |
| `build [--no-test] [--compiler=clang++\|g++]` | Parallel `-O3 -march=native -Wall -Wextra -Werror` build of all 10 unified binaries (9 tools + `das_tb_test`) and run `das_tb_test`                          |
| `verify-parity`                               | Deterministic `200g` NNB parity check (`benchmark_20row --play-mode=nnb`, `seed=30000000`) checking Mac↔Linux parity & `ms/mv`                               |
| `push-seed`                                   | Push minimal NNB seed bundle under `experimental/das_tablebase/data/l19_nnb/`                                                                                |
| `push <relpath...>` / `pull <relpath...>`     | Resumable `rsync --partial --progress` of paths relative to `experimental/das_tablebase/data/` (e.g. `l19/foo.tb.bin`, `l19_nnb/bar.nn.bin`)                 |
| `pull-nns [subdir]`                           | Pull all `*.nn.bin` under `data/` (or `data/<subdir>/`) from VM → Mac                                                                                        |
| `ls-data [subdir]`                            | List checkpoint files & sizes on the VM under `data/` (or `data/<subdir>/`)                                                                                  |
| `run <job> "<cmd>"`                           | Upload `<cmd>` verbatim to `~/logs/<job>.cmd.sh` and launch in detached `tmux` `tb-<job>` with log + `.rc`                                                   |
| `status [job]`                                | Show remote uptime/RAM/disk, active `tmux` sessions, and job completion exit codes                                                                           |
| `logs <job> [lines]`                          | Show job state (`RUNNING` / `FINISHED rc=...`) and tail last `N` lines (default `60`)                                                                        |
| `kill <job>`                                  | Send `Ctrl-C` and terminate `tmux` session `tb-<job>`                                                                                                        |

**Notes:**

- `remote_tb.sh` is verified against macOS stock **bash 3.2** and **openrsync (protocol 29)**; excluded directories (`/build/`, `/experimental/das_tablebase/data/`, `/experimental/four_row_tablebase/data/`, `/.git/`, `/node_modules/`) are protected from `--delete` on the VM.
- Remember all Section 0 tablebase invariants in [tetris_20row_tablebase_plan.md](tetris_20row_tablebase_plan.md#L13-L52) still apply on remote runs (disjoint seeds, `α <= 1.0`, `m >= 3× valMAE`, `maxVBoard` / Soft-MC `z` / OOD monotonicity gates); `caffeinate` is not needed on Linux.

---

## 6. Teardown Checklist (Before Deleting a VM)

1. Confirm no active jobs remain: `./experimental/das_tablebase/remote_tb.sh status`
2. Inspect remote checkpoints: `./experimental/das_tablebase/remote_tb.sh ls-data`
3. Pull all NNUEs and final champion checkpoints:
   ```bash
   ./experimental/das_tablebase/remote_tb.sh pull-nns
   ./experimental/das_tablebase/remote_tb.sh pull l19_nnb/<final.states.bin> l19_nnb/<final.nnb.tb.bin>
   ```
4. Delete the server in Hetzner Cloud Console (do not merely power off).

---

## 7. Verified First-Boot Baseline

Validated end-to-end on `CCX13` (`ubuntu-8gb-hil-1`, Hillsboro, Ubuntu 26.04 LTS x86_64, `2` AMD EPYC-Milan vCPUs with `avx2` + `fma`, `Ubuntu clang 21.1.8`, `7.6 GiB` RAM, `69 GiB` free NVMe):

- **Sync & build:** `47.3 MB` repo sync at `22.7 MB/s`; all binaries compiled cleanly (`0` warnings); unit tests PASS.
- **Seed push (`287 MB`):** `32.8 MB/s` (`8s` total).
- **Binary parity (`200g`, `bp5m_pl95_r2.nnb.tb.bin + bp5m_pl95_r1.nn.bin`, `seed=30000000`, `2-ply all`):** `336,426 ± 7,460`, `med = 375,200` (exact match with Mac median), `TRT = 56.08%`, `0.5587 ms/mv` on `2` vCPUs.
- **`tmux` runner (`run` / `status` / `ls-data`):** Verified verbatim remote command execution and atomic `rc=0` sentinel.
