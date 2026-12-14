# Compute-Time Estimation Reference & Accountability Scoreboard

**Audience:** Agents proposing or running builds, state generation, tablebase solves, teacher harvests, NNUE training, shootouts, benchmarks, or large artifact transfers.

## Mandatory Estimation Rules

1. **Same-host, same-RAM-mode rates only:** Always compute ETAs from the matching host and RAM-mode column in the chart below (or an earlier log from the exact same host and mode), and show the `units × rate` math alongside the estimate. Never extrapolate 61 GB resident-RAM cloud (`CCX43`, 16T) timings onto the 16 GB local Mac (8–10T), where multi-GB finite-horizon tablebases drop into **disk-streaming mode** and run 2×–9× slower.
2. **No gaming with wide ranges:** Before launching any job expected to take 5+ minutes, state a **single point estimate** (or a tight range no wider than ±20% around its midpoint). If a workload/host/mode combination is unmeasured, label it explicitly as *unmeasured on this host* with a conservative range, and add the measured rate to the chart once complete.
3. **Mandatory Scoreboard Entry (±25% rule):** After any compute job whose original estimate OR actual wall time is **≥ 5 minutes** finishes, append a row to the **Merits** or **Demerits** scoreboard below:
   - **Merits:** `|actual − est| / est ≤ 25%` (using the point estimate or range midpoint).
   - **Demerits:** `|actual − est| / est > 25%` — must include the specific root cause so future agents do not repeat it.
4. **Keep the chart fresh:** Whenever you measure a previously unmeasured host/mode combination or a major throughput shift, update the chart in the same edit.
5. **Never guess cache hit rates or batching speedups on multi-hour cloud jobs:** Whenever a change multiplies per-board work (e.g., M ensemble members × W windows × H horizons), compute raw FLOPs against measured host throughput **and/or** time a 1% batch slice (~30s) before quoting wall time or cloud cost to the user.

---

## 1. Measured Throughput Reference Chart

| Binary / Workload | Local 16 GB Mac (8–10T) | Hetzner CCX43 (16T / 61 GB NVMe) | Scaling & RAM-Mode Gotchas |
|---|---|---|---|
| `generate_20row` (FH 15M refresh, 2M games, v3) | Unmeasured (~1.5–2.5h est., streaming) | **~29m** (2M games, 69M moves) | Scales linearly with games; FH `SRTBS001` drops to disk-streaming on 16 GB Mac. |
| `solve_20row` (0-frame stationary, 5M / 15M) | **~8–10m** (5M 10Hz, 10T); **~2.1m** (2.67M Hard 30Hz, 10T; ~2.4s/M/outer); **~5.8–5.9m** (2.67M Soft 30Hz v3 256×64, 10T: ~3.8m outer-1 `bestOutStore` + ~7–9s/outer → ~10–11m at 5M) | **~12–15m** (15M, 16T) | Always bootstrap stationary `V_RT` here before `solve_rt_20row`. |
| `solve_rt_20row` (15M stationary `V_RT`, K = 2) | **~2.0–2.5h** (v2, `--policy-cache=disk`, 10T) | **~2.5–3.5h** (v3 256×64, `--policy-cache=ram`, 16T) | v3 256×64 boundary adds ~20–25% vs v2 128×64; `--policy-cache=disk` mandatory on 16 GB Mac. |
| `solve_fh_20row` (V_out = 0 R1, 15M × 30 slices) | **~22.7m** (graph 12.9m + solve 9.8m, 10T) | **~21.8–30.8m** (`r1_solve.log`: 12.5m graph + 9.1m solve) | V_out = 0 skips boundary NN + band sidecars (62 GB disk). |
| `solve_fh_20row` (soft-boundary v3 256×64, 15M × 30 slices, 3 bands, M = 1) | **~46m** (v2 20 slices, 10T); 30-slice v3 unmeasured (~2.5–3.5h, ~206 GB disk) | **~1h 46m** fresh (13.7m graph + 92m solve) / **~1h 22m** cached graph | Reusing `--graph-cache` saves ~14m; each band writes/reclaims ~112 GB sidecar on NVMe. |
| `solve_fh_20row` (`--boundary-bands=0` exact 5-win, M = 3, v4 256×64, 15M × 30 slices) | Unmeasured (infeasible w/o 200+ GB free disk & ~15–20h) | **~7h 06m** cached (426m: Win 0 6h = 63.4m, Win 1–4 10h = 90.2m ea) / **~7h 18m** fresh (+12.4m `SRFHGR02`) | **9.5% cache hit rate** on 32M slots (1.95B unique M = 3 evals/win = 9.74B/solve); 168.55 GB 6-slice sidecar. |
| `harvest_out_of_tb_teacher_20row` (stationary 5M 30Hz / 15M `V_RT`, v3) | **~5.0–5.3m** (12k dec, 5M 30Hz 10T, ~26s/1k) / **~5.5–8.5m** (16k dec); 15M `V_RT` unmeasured (~25–35m/12k est.) | **~8–13m** (12k dec) / **~16m** (16k dec) | Stationary 5M–15M TB stays resident in 16 GB Mac RAM; 30Hz `k2=3` steady-state runs ~26s/1k (~20% faster than a 1k warmup slice). |
| `harvest_out_of_tb_teacher_20row` (FH 15M `SRTBS001`, v3/v4) | **~8.4m per 1k dec** (~100m per 12k, **streaming** 8T) | **M = 1: ~13m** / 16k; **M = 3: 26.9m** / 16k + **8.2m** / 2.4k disjoint val (**35.1m** total, **resident** 16T) | M = 3 ensemble leaves ~2× harvest time vs M = 1; **~6–9× slower on 16 GB Mac** (band-streaming mode). |
| `nnb_playout_labeler` (full-depth h=1000, M=32, fv3 192×64 NN-only walker) | **~12m per 3k boards** (96k episodes, ~35M moves, 8T) | Unmeasured | **~0.15–0.17 ms·core/move** measured — ~4× the playout plan's h=4-era 0.037 ms·core/move (full fv3 chooser eval per move + long episodes). Time a small slice before quoting labeling jobs; cost scales boards × M × avg pieces. |
| `train_nn_20row` (v3 256×64, 1.0M clean dec) | **~8.9m** (50 ep cold 30Hz 7-out, 10T; 10.6s/ep); **~12.0s/ep** w/ U2 teacher (40 ep ~8.0m, 25 ep ~5.1m, 35 ep ~7.2m, 20 ep ~4.2m); **~12–16m** (14-out RT) | **~6.3–10.2m** (30–50 ep) / **~3.8–4.5m** (20–25 ep, 16T) | 7-out NB `SRNNV001` is ~1.4× faster than 14-out RT on Mac 10T; v2 128×64 (600k dec, 35 ep) is ~3.5m on Mac. |
| `eval_dig_suite_20row` / `dig_benchmark_20row` (500 × 4, v3 256×64) | **~1.5–2.5m** (10Hz RT, 10T); **~9–11s/arm** (~20s hybrid+NN, 30Hz 5M, 10T; harvest 500 states ~5.7–7.6m) | **~50–70s** (16T) | Stationary TB stays resident on both hosts. |
| `fh_shootout_20row` (1,000g L = 200→230, v3 256×64, 3-ply) | **~11–16m / arm** (8T streaming: newTB ~11–13m, oldTB ~14–16m; `stat_only` ~7.3m; v2 ~8.5m) | **~5.2–6.3m / arm** (2,000g: ~12–13.5m / arm; `stat_only` ~3.7m / 1k, ~7.2m / 2k, 16T resident) | **~2.2–2.8× slower on Mac** (8T + SSD streaming). Lower TB hit rate (m = 0.015 or weaker NN) adds +15–25% per arm. |
| `benchmark_20row` Stationary L19 0→100 (1,000g, v3, 3-ply) | **~12–16m** (500g L19→29 w/ FH v3: **16.2m**, v2: **12.6m**, 10T) | **~10.2–10.4m** (1,000g L19 0→100, 16T) | Scales linearly with games; FH v3 adds ~25–30% vs FH v2. |
| `benchmark_20row` Full 18→29 (300g / 500g, 3-TB v3, 3-ply) | **~14.7m** (300g FH v3, 10T) / **~12.0m** (300g FH v2, 10T); 500g ~24–25m | **~7.5m** (300g) / **~12.7–13.2m** (500g, 16T) | ~2.0× slower on Mac; higher `mFh` (0.15 vs 0.05) trims ~5% wall time via higher TB hit rate. |
| `rsync -avz --compress-level=1` (12 GiB `SRTBS001` pull) | **~21m** on home Wi-Fi (~10 MB/s avg); **~25–50m** on hotspot (~4–8 MB/s) | — | Compresses ~1.16× (`SRTBS001`); small files (states/teachers/NNs/logs, 342 MB) compress ~5.9× (~20s). |

---

## 2. Merits Scoreboard (Within ±25% of Original Estimate)

| Date | Host | Computation | Original Est | Final Time | Error | Notes |
|---|---|---|---:|---:|---:|---|
| 2026-12-06 | CCX43 (16T) | `fh_shootout_20row` 5-arm 1,000g upper-margin sweep (`f6a_s3_hi_margin_1k`) | 27m | 28.2m | +4.4% | Anchored on same-host F6a Stage 2 per-arm rate. |
| 2026-12-06 | CCX43 (16T) | `fh_shootout_20row` 4-arm 1,000g peak-margin sweep (`f6a_s4_peak_1k`) | 19m | 20.8m | +9.5% | Anchored on same-host Stage 3 per-arm rate. |
| 2026-12-06 | CCX43 (16T) | `benchmark_20row` 300g + 500g Full 18→29 (`mFh = 0.150`) | 20m | 20.2m | +1.0% | Anchored on same-host F6b 500g (`13.2m`) rate. |
| 2026-12-07 | CCX43 (16T) | `train_nn_20row` Phase E5 3 × 50-ep cold `SRNNF002` (`r1_nn_{a,b,c}`) | 30.6m | 27.3m | −10.8% | Anchored on same-host Step 5.3f 50-ep v3 256×64 rate (`3 × 9.1m`). |
| 2026-12-07 | CCX43 (16T) | `train_nn_20row` Phase E6 3 × (35-ep cold + 15-ep polish) (`r2_nn_{a,b,c}`) | 28.2m | 28.7m | +1.8% | Anchored on same-host 40-ep + 20-ep rates (`3 × 9.6m`). |
| 2026-12-08 | CCX43 (16T) | `solve_fh_20row` Phase E6 Round 2 (`r2_solve`, `--boundary-bands=0`, M = 3, v4 256×64, fresh graph) | 438m (7.30h) | 438.1m (7.30h) | 0.0% | Re-anchored on measured Window 0/1 sidecar + sweep times after the first-quote demerit; Windows 2–4 reproduced Window 1 within 4s. |
| 2026-12-08 | CCX43 (16T) | `harvest_out_of_tb_teacher_20row` Phase E6 Round 3 16k train + 2.4k disjoint val (M = 3 leaves) | 35.1m | 39.0m (30.7m + 8.3m) | +11% | Anchored on same-host Round 2 M = 3 harvest rate (`26.9m` + `8.2m`); Round 3 `TB_R2` frontier is slightly harder to fill. |
| 2026-12-11 | Local Mac (8T) | Autonomous γ-sweep chain: 4× `solve_20row` 5M + 3× harvest 12k + 2× labeling pools (h=80) | ~10m/solve, ~9–13m/harvest, ~8m/pool-label | 9.3–10.3m/solve, 8.7–13m/harvest, ~8m/pool | within ±25% | Anchored on same-session measured stage rates (outer-1 boundary scoring ~440s dominates solves). The one miss (full-depth screen pricing) is in Demerits. |
| 2026-12-13 | Local Mac (10T) | `generate_20row --seed-eval --input-speed=30hz` (`r0_2p67m.states.bin`, 250k games, 62.1M moves) | 14.0m | 14.1m | +0.7% | Anchored on EZ-0 Mac 10T `eval2ply safe` rate (69–87k mv/s); produced 2.67M pure `visits >= 2` boards (34.3M raw uniques, `sibFill=0`). |
| 2026-12-13 | Local Mac (10T) | `train_nn_20row` `pp_r0_2p67m_de55` (cold v3 256×64, 1.0M dec, 50 ep, 30Hz 7-out) | 9.0m | 9.1m | +1.3% | Anchored on Stage A.2 measured rate (8.9m). |
| 2026-12-13 | Local Mac (10T) | `solve_20row` `pp_r1_2p67m` Soft MPI (2.67M 30Hz, v3 256×64 boundary, `--policy-cache=ram`) | 6.0m | 5.8m | −3.3% | Outer-1 `bestOutStore` took 3.7m; outers 2–16 took 6.7–9.6s each (halted cleanly on post-solve `holes > 0` gate). |
| 2026-12-13 | Local Mac (10T) | EZ-2 Stage B-fast (`pp_r1_2p67m` Soft MPI `lcb4` + cold v3 256×64 50 ep + 200g probes) | 15.1m | 15.5m | +2.6% | Solve 5.9m (est 5.8m) + distill 9.2m (est 9.0m) + probes 0.4m. |
| 2026-12-13 | Local Mac (10T) | `train_nn_20row` `pp_r0_2p67m_wd5e4` (cold v3 256×64, 1.0M dec, 40 ep, `--weight-decay=5e-4`) | 6.3m | 6.6m | +4.8% | Anchored on 9.7s/ep measured rate; eliminated weight explosion cleanly. |
| 2026-12-13 | Local Mac (10T) | EZ-2 `pp_r1_2p67m_wd` (Soft MPI `wd5e4 m=1.50` + cold v3 256×64 50 ep `wd=3e-4` + 200g probes) | 14.5m | 15.3m | +5.5% | Solve 5.7m (`z=0.16`, `steps=114.9`, 0-hole `maxV=8.09`) + distill 8.6m + probes 1.0m. |
| 2026-12-13 | Local Mac (10T) | EZ-2 `pp_r2_3p75m` (Soft MPI 3.75M `m=1.15` + cold v3 256×64 50 ep `wd=3e-4` + 200g probes) | 17.4m | 19.1m | +9.5% | Solve 8.4m (`E=8.134`, `z=1.45`, `steps=223.3`, 0-hole `maxV=10.65`) + distill 9.4m + probes 1.3m. |
| 2026-12-13 | Local Mac (10T) | EZ-2 Stage C Step B0 (`pl990_b0_3p75m` solve `m=1.40` + cold v3 256×64 50 ep + 200g probes) | 20.5m | 20.0m | −2.7% | Solve 9.4m (`E=10.637`, `z=0.01`, `steps=221.9`, 0-hole `maxV=11.97`) + distill 9.2m + probes 1.4m. |
| 2026-12-13 | Local Mac (10T) | EZ-2 Stage C R1 (`pl990_r1_3p75m` solve `m=1.25` + cold v3 256×64 50 ep + 200g probes) | 19.5m | 19.4m | −0.8% | Solve 8.6m (`E=11.713`, `z=0.57`, `steps=201.2`, 0-hole `maxV=12.92`) + distill 9.4m + probes 1.4m. |
| 2026-12-13 | Local Mac (10T) | EZ-2 Stage C R2 (`pl990_5m` state growth + solve `m=1.10` + cold v3 50 ep `wd=1.5e-4` + probes) | 43.8m | 39.0m | −10.9% | State-gen 14.5m (5.0M target reached early!) + solve 11.9m (`E=13.556`, `z=0.60`, `steps=305.7`) + distill 10.6m (`Messy p95=0.961`) + probes 2.0m (99.5% goal!). |
| 2026-12-13 | Local Mac (10T) | EZ-2 Stage D U1 Hard `V_out=0` solves (`pl985_r0_5m` + `pl975_r0_5m`, 5M `--policy-cache=ram`) | 9.0m | 9.3m | +2.8% | `pl985` 4.94m (`E=8.012`, `steps=356.1`) + `pl975` 4.24m (`E=5.628`, `steps=302.3`, 69.4% TRT TB-only). |
| 2026-12-13 | Local Mac (10T) | EZ-2 Stage D `pl975_r1_5m` (40-ep distill r0 + 5M Soft MPI `m=1.03` + 40-ep distill r1 + 200g probes) | 27.5m | 29.9m | +8.7% | Distill r0 7.9m + solve r1 11.3m (`E=6.261`, `z=0.52`, `maxV=7.05` 0h) + distill r1 8.4m (`valMAE=0.135`, `Messy p95=0.595`) + probes 2.0m (1,141k 3-ply, 72.7% TRT). |
| 2026-12-13 | Local Mac (10T) | EZ-2 Stage D `pl985_r1_5m` (40-ep distill r0 + 5M Soft MPI `m=1.15` + 40-ep distill r1 + 200g probes) | 29.5m | 30.1m | +1.9% | Distill r0 8.0m + solve r1 12.1m (`E=9.310`) + distill r1 8.3m (`valMAE=0.185`, `3hole_H12=+1.71` regressed survival to 34.5%) + probes 1.5m. |
| 2026-12-13 | Local Mac (10T) | EZ-5 Held-Out `seed = 700,000` benchmark suite (`eval2ply`, `precompute` 100g, `pl990` 3×1k, `pl975` 3×500, uncapped 50g) | 19.7m | 21.2m | +7.6% | Anchored on measured 30Hz move rates (`precompute` 5.7m/100g, 2-ply 2.6m/1k, 3-ply 2.7m/1k, uncapped 1.8m/50g). |
| 2026-12-13 | Local Mac (10T) | EZ-4 Step 4.2 `pl975_5m` U2 Dig Curriculum (Steps 0–8c: 500 dig + T1..T4 56k + 5 NNs + 5M re-solve + 200g probes) | 87.2m | 73.4m | −15.8% | Steady-state 12k/16k harvests ran ~25–26s/1k (vs 32.5s/1k 1k slice) and dig evals ran ~18s/step (vs 66s est); solve 11.0m, NNs 12.0s/ep. |
| 2026-12-13 | Local Mac (10T) | EZ-4 Step 4.2 `pl990_5m` U2 Dig Curriculum (Steps 0–8c: 500 dig + T1..T4 56k + 5 NNs + 5M re-solve + 200g probes) | 90.5m | 75.6m | −16.5% | Same steady-state harvest + dig-eval speedups; Step 8a solve 11.7m (`outer=15`, `E=15.387`), `NN_final` 4.3m, `bench200` 1.8m. |

---

## 3. Demerits Scoreboard (Outside ±25% of Original Estimate)

| Date | Host | Computation | Original Est | Final Time | Error | Root Cause |
|---|---|---|---:|---:|---:|---|
| 2026-12-06 | Local Mac (8T) | `fh_shootout_20row` 4-arm 1,000g Old 210–229 baseline (`old_eg210_1k_seed31m`) | 22.5m | 44.8m | +99% | Underestimated Mac 8T SSD-streaming cost for `v3 256×64` arms (`14–15m/arm` actual vs ~6m assumed). |
| 2026-12-06 | Local Mac (8T) | `harvest_out_of_tb_teacher_20row` 3 × 1,000-dec FH probes (`Old 210–229 TB`) | 2.5m | 25.8m | +931% | Extrapolated CCX43 61 GB resident harvest speed (~1m/1k) onto 16 GB Mac disk-streaming mode (`8.4m/1k`). |
| 2026-12-06 | Local Mac (8T) | `fh_shootout_20row` 5-arm 1,000g TB×NN cross-swap (`cross_swap_1k_seed31m`) | 30m | 67.5m | +125% | Anchored on CCX43 16T resident rate (`~6m/arm`) despite having just measured `14–15m/arm` on the same Mac. |
| 2026-12-07 | CCX43 (16T) | `solve_fh_20row` Phase E5 V_out = 0 seed solve (`r1_solve`, 15M × 30 slices) | 30.8m | 21.8m | −29% | Did not discount `f1a_solve.log` sweep time (`17.0m -> 9.1m`) for Phase E2 Linux 41 GiB `.graph.bin` page-cache prefix pinning. |
| 2026-12-07 | CCX43 (16T) | `harvest_out_of_tb_teacher_20row` Phase E6 16k train + 2.4k disjoint val (M = 3 leaves) | 19.0m | 35.1m | +85% | Assumed +5% overhead for M = 3 `--nn` ensemble leaves (`1.05m/1k`), whereas M = 3 triples leaf NN evals in 2/3-ply Bellman search (`26.9m` train + `8.2m` `--exclude-keys-from` val). |
| 2026-12-07 | CCX43 (16T) | `solve_fh_20row` (`--boundary-bands=0`, M = 3, v4 256×64, 15M × 30 slices) & Endgame v2 pipeline quote | 68m / solve (8.7h / ~€3.50 total) | 426m / solve (26.0h / ~€10.40 unmitigated) | +526% (+199% total) | Expanded boundary NN passes by 11.5× (3 nets × 46 horizons = 138 vs Step 5.3f's 1 net × 3 bands × 4 horizons = 12) and guessed a ~65–70% hit rate on the 32M-slot boundary cache without FLOP-counting or timing a 30s batch slice; actual cache hit rate is **9.5%** (1.95B unique M = 3 evals/window = 9.74B/solve). |
| 2026-12-11 | Local Mac (8T) | `nnb_playout_labeler` γ-screen (3k boards × M=32, h=1000, per γ) | 5m per γ (15m for 3 γs) | ~12.2m per γ (~37m chain projected) | +144% | Priced full-depth episodes at the playout plan's h=4-era 0.037 ms·core/move without timing a slice on this host/path (Rule 5): the fv3 192×64 NN-only walker costs ~0.15–0.17 ms·core/move and episodes run ~350+ pieces, so per-γ screens cost ~12m, not 5m. Measured rate added to the chart; time a slice before quoting labeling jobs. |
| 2026-12-13 | Local Mac (10T) | EZ-2 Stage A (`solve_20row` 2.67M Hard 30Hz + `train_nn_20row` cold v3 256×64 1.0M 50 ep) | 17.5m (3.5m + 14.0m) | 11.0m (2.1m + 8.9m) | −37.1% | Anchored `train_nn_20row` on 14-out RT Mac rate (14m) instead of 7-out NB (8.9m, 10.6s/ep), and 30Hz `DROPS_AFTER_INPUT==1` Hard solve ran in 2.1m (~2.4s/M/outer). Both measured rates added to chart. |
| 2026-12-13 | Local Mac (10T) | `generate_20row` 30Hz `r1_5m` growth (`pp_r1_2p67m_wd`, `eps=0.04`, 1.5M games, 140.7M moves) | 10.0m | 22.4m (3.75M partial) | +124% | Timed move throughput accurately (`105–124k mv/s`), but underestimated 30Hz 35-move-branching birthday-paradox dilution (`140.7M` moves yielded `1.08M` new `visits>=2` boards on top of `2.67M`, `rawUnique=18.6M`); saved `3.75M` partial set cleanly. |
