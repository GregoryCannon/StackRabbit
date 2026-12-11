# Retrospective: Biased-Seed Dig Loop vs Playout-Grounded Loop for NNB Level 18 (Dec 10 Pilot)

## Glossary

- **NNB**: No-Next-Box play — the player commits to a placement for the current piece without seeing the next piece.
- **TB**: tablebase — exact solved values for millions of board states.
- **Boundary net**: a neural net (NN) frozen inside the solver to price boards outside the TB. Exits are paid `max(0, V_NN − m)` where m is the safety margin.
- **Dig teacher**: out-of-TB training data harvested by playing the current TB+NN, then labeling crisis boards (no good in-TB move) with exact 2–3 ply Bellman backups. Training on it teaches recovery play outside the TB.
- **Oracle (stick)**: realized discounted return on fixed canonical boards from playing 2,000 full episodes with a given policy. Used here as measured ground truth for board values.
- **Cliff (Δ)**: `(boundary value − margin) − E[V(0)]`. Negative means in-TB values sit above the frozen exit payoff — the solver is penalized for leaving the TB.
- **PPI**: playout policy iteration — generate labels from actual rollouts under the current net (no TB), retrain, repeat.
- **U2**: Universal Out-of-TB Curriculum — the standard dig-teacher curriculum (harvest → train → harvest → train → polish → final re-solve) from the universal training strategy doc.
- **fv3**: feature version 3 — the 335-input board feature set (base surface/hole features plus dig/surface/reach extras) every net here uses.
- **valMAE**: validation mean absolute error of the net against its training targets; **Messy p95** is the 95th-percentile signed overestimate on messy boards (holes or height > 8).
- **Soft-MC**: soft-boundary Monte Carlo — post-solve self-consistency check (z-score vs E[V(0)], plus in-TB run length "steps").
- **TRT**: Tetris rate — fraction of lines cleared as Tetrises. **TB Hit**: fraction of runtime moves whose child board is inside the TB. **OUT / allOut**: turns where the chosen (or every) child board is outside the TB.
- **Burn-unit (c)**: the value cost of burning one line instead of placing toward a Tetris, c = (1−γ)·E[V(0)] − 1/30 ≈ 0.11 Teq here; cliff sizes are quoted in these units.
- **pp**: percentage points (difference of two percentages). **SE**: standard error of a benchmark mean.

## The question

The standard strategy loop — solve TB, distill NN, train with dig teacher, re-solve TB with the new NN as boundary, repeat — had only ever been run from compliant starting points. This pilot asked: **if we deliberately seed the loop with a knowingly biased boundary (the Level 19 NNB champion net, used unscaled inside a Level 18 solve — recreating the failed Step 4.1 first attempt from the NB retrospective), will looping the dig teacher heal the bias?** A second question followed the first failure: can playout-grounded labels (PPI-style) rescue the loop, and does the dig teacher then work as originally hoped?

Everything ran at 5M boards, γ = 0.955/line (matched to the boundary net), fv3 192×64 nets (the locked NNB architecture), frozen state set throughout for comparability.

## Artifact registry (chronological)

All TBs and NNs produced by this pilot, in training order. Later sections refer to these by name only. All solves use the frozen 5M NB Level 18 state set unless noted; all nets are SRNNN002 fv3 192×64×7, Level 18. Runtime benches are 2,000 paired games (seed 30,000,000, 130-line cap, 1-ply) with the paired TB at margin 0.05 unless noted; dig recovery is the held-out 500-board Dig Suite (seed 50,000,000), NN-only, threshold V≥2.0 (scorer TB varies by branch — see caveat in Phase 3).

| # | Artifact | Trained on / inputs | Key metrics |
|---|---|---|---|
| 1 | tb0 (`.nnb.tb.bin`) | Cold solve, boundary = frozen L19 champion net (unscaled, margin 0.11, cross-level flag) | E = 3.142, steps 36.9, Soft-MC z = 0.89 |
| 2 | clean0 | Cold distill of tb0, ~495k decisions, 35 ep, danger-eps 0.50 (retry; first attempt kept as `_oodfail`) | valMAE 0.0302, Messy p95 +0.093; tb0+clean0 409,445; dig 53.4% |
| 3 | dig0 | Warm from clean0, dig teacher T0 (12k, tb0+clean0, out-margin 0.05), frac 0.30, 20 ep | valMAE 0.0363; tb0+dig0 388,549; dig 43.4% |
| 4 | nn0 | Polish of dig0, frac 0.10, 10 ep (used as tb1 boundary) | valMAE 0.0343; tb0+nn0 387,353; dig 41.7% |
| 5 | tb1 | Init tb0, boundary nn0, margin 0.11 | E = 3.179, steps 37.0 |
| 6 | clean1 | Cold distill of tb1, ~488k decisions, 35 ep, danger-eps 0.50 | valMAE 0.0295, Messy p95 +0.085; tb1+clean1 395,541; dig 54.1% |
| 7 | dig1 | Warm from clean1, teacher T1 (12k, tb1+clean1, out-margin 0.10), frac 0.15, 20 ep | valMAE 0.0343, OutOfTbVal top1 81.6% |
| 8 | nn1 | Polish of dig1, frac 0.10, 20 ep (used as tb2 boundary) | valMAE 0.0331; tb1+nn1 385,239; dig 52.8% |
| 9 | tb2 | Init tb1, boundary nn1, margin 0.10 | E = 3.224, steps 37.1; tb2+nn1 376,170 |
| 10 | dig_rw4 | Side A/B only: dig0 recipe with rank-weight 4.0 (vs 1.5), same data/seed | tb0+dig_rw4 388,756; dig 42.3% (nil effect) |
| 11 | gen1 | Warm from clean0 on playout labels (24,486 boards, clean0 NN-only rollouts, h=80 + clean0 bootstrap), value-only, 100 ep, best-val checkpoint | label-valMAE 0.174; standalone 376,942; dig 73.4% (suite in training pool); tb0+gen1 441,950 @ margin 0.65 |
| 12 | tb1g | Init tb0, boundary gen1, margin 0.55 | E = 3.306, steps 36.3 |
| 13 | tb2g | Init tb1g, boundary gen1, margin 0.30 | E = 3.488, steps 33.5; tb2g+gen1 441,209 @ runtime margin 0.25 (5,000g) |
| 14 | clean_g | Cold distill of tb2g, ~465k decisions, 35 ep, danger-eps 0.50 | valMAE 0.0264, Messy p95 +0.069; tb2g+clean_g 464,590; dig 71.7% |
| 15 | dig_g | Warm from clean_g, teacher from (tb2g, clean_g), 12k, out-margin 0.10, frac 0.15, 20 ep | valMAE 0.0309 |
| 16 | nn_g | Polish of dig_g, frac 0.10, 20 ep | valMAE 0.0288, Messy p95 +0.075; tb2g+nn_g **495,242** (5,000g: 494,651, Goal 82.2%); dig 76.3% |
| 17 | reserve800k + r3g states (state sets) | 800k stratified fringe reserve (tall-holed/mid-holed/tall-clean quotas from label pools, hi-epsilon gen, dig harvest, states0 tail; stick excluded), pinned under 4.2M fresh on-policy core boards (tb2g+nn_g rollouts, ε=0.08) | 5,000,000 boards, sibFill 0; avgMaxH 8.32, H≥12 11.3%, holes>0 50.0% |
| 18 | tb3g | Init tb2g, boundary nn_g, margin 0.15, on refreshed r3g states (warmMatched 2.55M) | E = 3.479, steps 38.5, Soft-MC z = 0.68; tb3g+nn_g **498,134** (5,000g, Goal 82.9%, Hit 82.4%); 2-ply 524,686 (2,000g) |
| 19 | tb_g975r0 | Fresh γ=0.975 solve, boundary nn_g unscaled (γ=0.955 net, margin 0.0), init tb4g, pure-core r4core states | E = 4.301 (depressed fixed point), steps 55.1 |
| 20 | clean_g975r0 | Cold distill of tb_g975r0, 600k decisions, 35 ep | valMAE 0.0454, Messy p95 +0.134; pool walker/bootstrap for PPI labels |
| 21 | gen975 | Warm from clean_g975r0 on γ=0.975 playout labels (clean_g975r0 walker, unscaled bootstrap, h=80), value-only | stick core MAE 0.31, bias −0.275 vs own-policy oracle |
| 22 | tb_g975r1 | Init tb_g975r0, boundary gen975, margin 0.35 (stick-maxpos-sized) | E = 5.539, steps 47.8; post-stick mean gap +0.134 (gate pass) |
| 23 | mixedclean_g975 | Cold mixed distill of tb_g975r1 + fringe150k at gen975 reads (15%) | tb_g975r1+mixed 479,264; dig 83.0% |
| 24 | control_g975 | Cold distill of tb_g975r1 only (A/B control) | valMAE 0.0356; 481,315; dig 80.8% |
| 25 | mixeddig_g975 | Warm from mixedclean_g975, teacher from (tb_g975r1, mixedclean), 12k, frac 0.15, 20 ep | valMAE 0.0393 |
| 26 | final975 (mixedpolish) | Polish of mixeddig_g975, frac 0.10, 20 ep | valMAE 0.0378; tb_g975r1+final975 **509,484** (5,000g, Goal 90.5%); dig 90.5% |
| 27 | gen975b | Warm from final975 on pass-2 playout labels (final975 walker, γ=0.975 unscaled) | stick bias +0.56 vs own-policy oracle (overvalues) |
| 28 | tb_g975r2 | Init tb_g975r1, boundary gen975b, margin 0.80 | E = 5.971, steps 45.2 — inflated anchor (post-stick mean gap −0.321); lineage abandoned, no dig stage |
| 29 | mixedp2 (failed) | Mixed distill of tb_g975r2 + fringe at gen975b reads | tb_g975r2+mixedp2 259,891 (Goal 48.3%); dig 60.4% — do not use |
| 30 | tb_g965r0 | Fresh γ=0.965 solve, boundary nn_g unscaled (margin 0.0), init tb4g, r4core states | E = 3.887 (depressed), steps 48.4 |
| 31 | clean_g965r0 | Cold distill of tb_g965r0, 600k decisions, 35 ep | valMAE 0.0341; pool walker/bootstrap for PPI labels |
| 32 | gen965b | Warm from clean_g965r0 on γ=0.965 playout labels (unscaled bootstrap), value-only | stick core MAE 0.201, bias +0.201, maxpos +0.431 |
| 33 | tb_g965r1 | Init tb_g965r0, boundary gen965b, margin 0.45 (stick-maxpos-sized) | E = 4.446, steps 42.4; post-stick mean gap −0.142 (gate pass) |
| 34 | mixedclean_g965 | Mixed distill of tb_g965r1 + fringe150k at gen965b reads (15%) | 453,090 (Goal 68.8%); dig 78.4% |
| 35 | control_g965 | Cold distill of tb_g965r1 only (A/B control) | valMAE 0.0279; 472,509 (Goal 74.4%); dig 80.0% |
| 36 | mixeddig_g965 | Warm from mixedclean_g965, teacher from (tb_g965r1, mixedclean), 12k, frac 0.15, 20 ep | valMAE 0.0312 |
| 37 | final965 (mixedpolish) | Polish of mixeddig_g965, frac 0.10, 20 ep | valMAE 0.0317, Messy p95 +0.080; tb_g965r1+final965 **514,098** (5,000g, Goal 88.2%); 2-ply 549,351 (500g, Goal 96.6%); dig 89.3% |
| 19 | fringe150k (state set) | Fixed 150k stratified subset selected once from candidate pools (tall-holed 37.5k, mid-holed 37.5k, tall-clean 28k, wreck/low-label/fringe redistribution; stick excluded); labels = nn_g plain π-reads | 150,000 boards, 150k read labels (reads in ~1 s) |
| 20 | r4core states (state set) | Pure on-policy compete refresh from r3g states (tb3g+nn_g rollouts, ε=0.08, oversample to 6M qualified then trim to cap; no pinned reserve) | 5,000,000 boards (prior kept 3.73M, new 1.27M, sibFill 265k); avgMaxH 8.40, holes>0 39.3% |
| 21 | tb4g | Init tb3g, boundary nn_g, margin 0.15, on r4core states (warmMatched 3.73M) | E = 3.497, steps 42.2, Soft-MC z = 0.38 |
| 22 | mixedclean | Cold mixed distill of tb4g: 521,518 TB decisions (w=1.082) + 142,500 fringe rows at nn_g π-reads (w=0.699, fringe share 0.15), 35 ep | tb4g+mixedclean 495,097; dig 81.3% (RecVal 2.480) |
| 23 | control clean (r4g_clean) | Cold distill of tb4g only (distill-only A/B control), 519,387 decisions, 35 ep | valMAE 0.0272, Messy p95 +0.075; tb4g+control 467,897; dig 73.6% |
| 24 | mixeddig | Warm from mixedclean, teacher from (tb4g, mixedclean), 12k seed 63M, out-margin 0.10, frac 0.15, 20 ep | valMAE 0.0305, Messy p95 +0.087, OutOfTbVal top1 79.2% |
| 25 | nn6 (mixedpolish) | Polish of mixeddig, frac 0.10, 20 ep | valMAE 0.0303, Messy p95 +0.078; tb4g+nn6 **499,408** (5,000g, Goal 86.6%); 2-ply 527,988 (500g); dig 83.8% |

The linear model from Phase 2 is not a file artifact (ridge coefficients in scratch space only) and is excluded from the registry.

## Phase 1 — The biased loop does not heal (rounds tb0→tb2)

The naming used in this phase (the pattern repeats with round index k):

- **tb0** — the first tablebase solve: 5M boards from the existing NB Level 18 state set (`nov28_18stat_nb_g975_5m_r2.states.bin`, frozen for all solves in this phase), γ = 0.955/line, cold-started (no `--init`), with the frozen L19 champion net as boundary at margin 0.11, scale 1.0 (unscaled — the deliberate bias). Converged E[V(0)] = 3.142.
- **clean0** — a clean cold distillation of tb0 only: `train_nn_20row` on tb0 with no warm start and no guide net, fv3 192×64, ~495k on-policy decisions, 35 epochs, standard loss (val-weight 3.0, child-val-weight 3.0, rank-weight 1.5, Huber δ 0.25), danger-eps 0.50. No dig teacher involved. "tb0 + clean0" runtime rows pair this net with tb0.
- **nn0** — tb0's dig-trained net: first a dig teacher dataset harvested from (tb0, clean0) — 12k crisis decisions labeled by 2–3 ply Bellman backup — then a warm dig train from clean0 on that teacher (out-of-TB fraction 0.30, 20 epochs) followed by a 10-epoch calibration polish (fraction 0.10). The polished file is what "nn0" refers to throughout (tb1 then uses nn0 as its boundary). Round 2's tb1/nn1/clean1 follow the same pattern with gentler dig knobs (fraction 0.15, lower lr, 20-epoch polish).
tb0 was solved with the frozen L19 champion as boundary (via a new explicit `--boundary-allow-cross-level` solver flag; the net's L19 features were used as trained). It converged cleanly by the usual gates (E[V(0)] = 3.142, Soft-MC z = 0.89, healthy maxVBoard) — but the oracle stick showed it uniformly undervalues everything by ~0.5–0.7 Teq (hybrid oracle beats TB claims at every height. The stick's PerPiece control column — the same episodes re-discounted per piece instead of per line — sits far from the TB claims (0.88 at H0 vs TB 3.14), which excludes the alternative explanation that the solve was mis-stamped (actually solved PerPiece while claiming PerLine): under a mis-stamp, the PerPiece column would match the TB. The gap is genuine boundary depression, not a units error). Two further dig-loop rounds (tb1, tb2) barely moved:

| Round | E[V(0)] | Cliff Δ | Steps | Runtime (matched NN) | Dig recovery |
|---|---:|---:|---:|---:|---:|
| tb0 + clean0 | 3.142 | −0.140 (−1.3 burn-units) | 36.9 | 409,445 | 53.4% |
| tb0 + nn0 (dig) | — | — | — | 387,353 | 41.7% |
| tb1 (nn0 boundary) | 3.179 | −0.148 | 37.0 | 379,372 | — |
| tb2 (nn1 boundary) | 3.224 | −0.144 | 37.1 | 376,170 | — |

Dig training *hurt* (round 1: −22k runtime, −11.7pp dig recovery; adjusted gentler knobs in round 2 halved the damage but stayed negative). A controlled A/B varying only rank-loss weight (1.5 → 4.0, identical data/seed/recipe) produced **identical** results (dig 42.3% vs 43.4%, runtime +207 points on ±4.2k SEs): with echo (Bellman) targets, rank weight is a dead knob.

## Diagnosis — the stick chart

Scoring every net against realized play on canonical boards (the "stick") separated three effects:

1. **Uniform TB depression.** Oracle − TB ≈ +0.5–0.7 at all heights in tb0, shrinking only ~0.05–0.1 per biased round. Distilled nets reproduce TB values within ±0.05 in-TB — distillation works; the anchor is wrong.
2. **Clean tall boards are genuinely alive at L18** (oracle H12 = 3.73, H14 = 3.36, vs dead at L19). The loop *did* learn this: H14 reads climbed clean0 1.82 → nn1 2.73 toward the oracle.
3. **Holed-tall boards are where the teacher poisons everything.** 3hole_H12: oracle 0.107 (dies in ~12 pieces under any policy tried) vs clean0 0.711 → nn0 0.917 → clean1 1.964 → nn1 1.610. At L19 clean-vs-holed at height never needed distinguishing (both dead); at L18 the distinction is worth ~3.6 Teq. The Bellman-max teacher labels those boards by cashing the leaf net's positive errors, each round baking the inflation into the next TB. The Dig Suite is dominated by exactly this class (avg height 9.2, 1.71 holes) — hence dig training reliably made dig score worse.

**The echo effect (why short-horizon labels cannot fix a warped anchor).** Both teacher mechanisms used in this pilot — 2–3 ply Bellman backup and truncated playouts — end at a discounted terminal value: the label is a few moves of realized reward plus γ^lines × (leaf value). Over 2–3 pieces (~1 line), γ^lines ≈ 0.95, so **over 90% of the label mass is the leaf value itself** — tb0's warped values where the backup hits the TB, clean0's warped reads where it does not. The new information per label is only the small realized-reward slice, and even that slice is spent choosing the max over warped leaves. Short-horizon training therefore mostly restates the anchor's beliefs back to the student (echo), with the amplification of point 3 on top: the max operator systematically selects the leaves where the anchor is most optimistic. This is why two dig rounds left the cliff at about −1.3 burn-units — an effective penalty larger than one burned line for leaving the TB, warping hybrid play toward staying inside it (burning lines or accepting holes) instead of exiting onto boards the boundary undervalues — and why the fix in Phase 2 had to lengthen the grounded fraction: at h = 80 pieces (~29 lines) the bootstrap weight falls to γ^29 ≈ 0.26, so ~74% of each label is realized play rather than recycled belief.

## Phase 2 — Playout grounding (linear gate, then gen1 NN)

Two students were trained on the *same* clean0-playout labels (24,486 diverse boards; h=80 pieces + clean0 bootstrap, ~74% grounded; stick boards held out):

- **Linear model** (ridge on fv3 + interactions): alive-board bias +0.033, MAE 0.184 vs clean0's −0.472/0.516 — grounded levels from its own policy's returns. But wild extrapolation on rare strata (3hole −2.83, dead slabs to −6.3) without clipping.
- **Gen1 NN** (warm from clean0, value-only on the same labels): stick alive errors ~0.1, 3hole read −0.157 (err −0.26), dig recovery 73.4% (caveat: suite boards were in its training pool), standalone 376,942 ≈ clean0's 373,195. Paired with the depressed tb0 it collapses at standard margin (130k, TB Hit 7.7% — OUT always wins by ~0.55) but at margin 0.65 reaches **441,950**, beating tb0+clean0's 409,445.

This is PPI in structure (labels from current-policy rollouts, bootstrap from the current net, TB-free training), with two deviations from the playout plan: h=80 instead of 8 (bootstrap weight 0.26 vs ~0.9), and value-only training (no rank groups — survived here thanks to warm start + best-val checkpoint, where the playout plan needed rank to avoid regression).

## Phase 3 — Grounded re-solves, then U2 on the grounded TB

Re-solving with gen1 as boundary lifted the TB in two steps (margin sized 0.55 then 0.30 — the first over-conservative, sized from label-noise-inflated valMAE rather than gen1's true ~0.1 stick MAE):

| TB | Boundary margin | E[V(0)] | Steps |
|---|---:|---:|---:|
| tb0 (L19 boundary) | 0.11 | 3.142 | 36.9 |
| tb1g | 0.55 | 3.306 | 36.3 |
| tb2g | 0.30 | 3.488 | 33.5 |

The "g" suffix marks the grounded lineage, as opposed to the biased tb1/tb2 rounds from Phase 1: tb1/tb2 each used the previous round's dig net (distilled from the warped TB) as boundary, while tb1g branches directly off tb0 with the playout-trained gen1 as boundary and tb2g re-solves from tb1g with the same gen1 boundary at a tighter margin. For reference, tb2g paired with gen1 itself (pre-dig-trainer) benches at 376,733 at runtime margin 0.05 and 434,340 at margin 0.25 (5,000 games) — gen1's levels sit ~0.22 above tb2g, so it needs the compensating margin, and the final dig stage (next table) is worth ~+60k over gen1 at matched margin.

One grounded solve gained +0.164 — more than two biased rounds combined (+0.082). Then the full dig recipe (cold distill → harvest → dig train → polish) anchored on tb2g:

| Net (all paired tb2g) | valMAE | Dig nn-only | Runtime 1-ply |
|---|---:|---:|---:|
| clean_g (distill only) | 0.0264 | 71.7% | 464,590 |
| nn_g (dig + polish) | 0.0288 | **76.3%** | **495,242** (Goal 82.0%) |

Dig training on a grounded anchor helps (+30.7k runtime, +4.6pp dig) — the exact opposite of its effect on tb0. tb2g+nn_g at 495k is the pilot's best artifact (for scale: the original biased tb0+clean0 was 409k; the L19 NNB champion scores ~338–368k at the harder level).

**Score summary.** The headline progression at 1-ply, margin 0.05, paired seeds: tb0+clean0 **409,445** (2,000g) / 406,012 (5,000g, Goal 56.6%) → tb2g+clean_g **464,590** (Goal 71.0%) → tb2g+nn_g **495,242** (Goal 82.0%), confirmed at 5,000 games (**494,651**, Goal 82.2%, median 540,740). That is +88,639 (+21.8%) over the biased starting pairing on the 5,000-game paired set, with Goal rate up 25.5 points. Adding 2-ply allOut search lifts tb2g+nn_g further to **529,328** on 500 games (Goal 93.4%). For calibration, the pre-dig gen1 pairings plateau at ~441k even at their optimal compensating margins, so the final dig stage's +31k over its own clean distill — and +54k over the gen1 plateau — is the grounded-anchor dividend. All runs are tabulated in the appendix.

Caveat: dig-suite evals across branches used different scorer TBs (tb0 vs tb2g, same γ); RecoveryVal is realized return and comparable, but the ≥2.0 recovery threshold is scorer-relative — the runtime benches (unconditional, paired seeds) are the cleaner evidence, and they agree.

## Phase 4 — State refresh with diversity reserve, and tb3g

**Question:** does reserving fringe boards *inside* the TB preserve out-of-TB knowledge across generations? **Answer:** barely — the refresh bought ~+3.5k runtime and +1.7pp hit rate. Fringe diversity belongs in the distillation data, not in TB slots (see Interpretation).

- **Review gate first:** the session's code changes (cross-level flag, prober/labeler/trainer L18 parametrization) passed the standard parallel 3-reviewer gate (logic, readability, perf & scale — all PASS-WITH-FIXES, no HIGH) before any generation. Fixes applied beforehand: trainer level from labels stamp/warm net with validation, prober legacy-net check via `nnLevelMatches`, labeler raw-score level from the net, solver/prober flag hygiene, runbook stamp invalidation on FORCE.
- **Reserve design:** candidate pools (hi-epsilon exploration generation, a fresh 5,000-board dig harvest under tb2g+nn_g, the Phase 2 label pools, the original states0 tail) stratified by height/holes/buried-bottom holes; 800k selected under per-bucket quotas — tall-holed 200k, mid-holed 200k, tall-clean 150k, wreck/low-label remainders, fringe redistribution; stick boards excluded.
- **Generation:** the 800k reserve pinned under 4.2M fresh on-policy core boards — exactly 5,000,000 boards, sibFill 0, far fringier than a plain on-policy set (avgMaxH 8.32, 50% holed).
- **Solve (tb3g):** nn_g boundary at margin 0.15. Converged healthy — E = 3.479 (flat vs tb2g), steps 38.5 (up from 33.5), Soft-MC z = 0.68 — but E and runtime barely moved.
- **Runtime:** tb3g+nn_g **498,134** (5,000g, Goal 82.9%, Hit 82.4%) and **524,686** at 2-ply (2,000g, Goal 93.6%), vs tb2g+nn_g's 494,651 / 529,328 (500g). Standalone nn_g (no TB) benches 461,691 (5,000g, Goal 82.7%) — most fringe competence now lives in the net itself.
- **Stick check:** under the stronger tb3g+nn_g oracle policy (now realizing 4.175 at H0, surviving ~97 pieces on 3hole_H12 vs ~12 under the old hybrid), the remaining oracle−TB gap is margin/coverage-shaped rather than anchor warp.

**Interpretation:** pinned fringe boards inside the TB are mostly boundary-priced (their solved values derive from prior-gen NN exits plus sparse in-TB continuations), so they neither teach the next NN directly nor much improve mainline hit rate, while diluting core slots 5.0M → 4.2M. The same boards are better used as a *distillation dataset* — a fixed stratified pool, re-labeled each round by the prior-gen net (plain π-reads; persistence is step 3's job, grounding stays step 4's), subsampled and weighted into the clean distill so fringe knowledge survives the TB bottleneck without occupying TB slots. That mixed-distill variant is designed below and implemented in Phase 5.

### Proposed next iteration — mixed distillation with a fixed fringe pool (implemented in Phase 5)

The loop step this changes is clean distillation (step 3 of the standard loop). Steps 1–2 and 4 are unchanged:

1. **Previous final net** (currently nn_g) is the boundary for the next TB solve, as today.
2. **TB solve** as today — but on a pure on-policy core state set (full 5M core slots; no pinned reserve), since fringe boards no longer need TB residency to persist.
3. **Mixed clean distill (new):** train cold on a *combination* of (a) ordinary TB-distillation decisions sampled from the new TB, and (b) a fixed stratified fringe subset (~150k boards selected once from the pool, below) labeled with the *previous* net's plain π-averaged reads. Plain reads, not 2-ply expectimax: step 3's job is faithful function preservation, and a 2-ply max re-evaluation would add max-bias inflation on exactly these boards. (Bias removal remains step 4's job via the dig teacher anchored on the new TB; in the grounded lineage the previous net is already grounded, so persisting its fringe function is protective, not harmful.) Use the *same* subset every round, at ~15% of total decision weight initially (sweep 0% / ~15% / ~30% as the control): persistence needs the same boards re-labeled by each successive net, and a fixed subset keeps round-to-round attribution clean (no sampling redraw noise).
4. **Dig train + polish** as today, anchored on the new TB.

Pool logistics:

- **Materialize the subset once:** generate candidate boards once (Phase 4's pools: hi-epsilon generation, dig harvest, label pools, states0 tail — minutes of compute), stratify them, and store only the selected fixed ~150k subset (maximal (height × holes × buried-bottom) coverage, stick boards excluded). No large reservoir is kept: if a larger or different subset is ever needed, regenerate candidates fresh under the then-current policy (which is arguably better than reusing stale candidates anyway). The subset file is a dataset, not a TB input, so nothing downstream depends on its residency.
- **Fresh labels each round:** fringe labels are recomputed from the current previous-gen net (reads only — seconds to minutes), so values track the improving net while board coverage stays fixed. This is the anti-forgetting property: every stratum is in the training mix every generation.
- **Small rotating supplement:** ~10–20% of each round's fringe rows can be fresh boards harvested under the current policy (dig harvest + hi-epsilon generation), rotating through the supplement slot while the fixed subset carries continuity. Swapping dataset boards costs nothing (no solver dependence); the fixed majority tracks the moving frontier only via this supplement.
- **Implementation:** extend `nnb_label_trainer` (or a sibling mixed trainer) to merge TB-distillation decisions from the existing sampler with fringe value rows (key + prior-gen read, all seven slots supervised to the read, as in the current label trainer) into one `trainTinyDasNet` call. A two-stage variant (distill, then fine-tune on fringe rows) is simpler but risks stage-1 forgetting and muddies attribution; single mixed training is preferred.
- **Evaluation gates:** dig recovery on a *fresh* suite harvested under the current policy with a seed disjoint from the pool (the existing suite and gen1's pool boards overlap, inflating gen1's 73.4%); stick reads for the holed-tall stratum; paired runtime vs the distill-only control at matched margin. Success = dig recovery retained within ~5pp of the previous dig net *after* a clean distill (vs the ~20pp drop measured clean0-vs-gen1), with no runtime regression.

Estimated cost: implementation + review ~1–2 h; per round, fringe labeling ~1 min, mixed training ~6 min, dig stage unchanged (~25 min).

## Phase 5 — Mixed distillation implemented (fringe persistence at step 3)

**Question:** does adding prior-gen fringe rows to the clean distill preserve dig/out-of-TB competence through the TB bottleneck, as measured against an identical distill-only control? **Answer:** yes — +27k runtime and +7.7pp dig recovery at the clean stage alone, before any dig training.

- **Implementation:** `nnb_label_trainer` gained a mixed mode (`--tb` samples TB-distillation decisions via the standard NNB sampler and merges them with fringe label rows at a `--fringe-frac` share of total sample weight; universal loss weights in mixed mode, final-epoch selection since pooled val mixes distributions). Passed the parallel 3-reviewer gate (logic/perf/readability, all PASS-WITH-FIXES) with fixes applied before the run: cold-mixed fv3 default, discount-mode match check, rank rows excluded from fringe weighting, `tb.clear()` after sampling, explicit error for mixed flags without `--tb`.
- **Fringe dataset:** fixed 150k subset selected once from the candidate pools (same quotas as the Phase 4 reserve, scaled; stick excluded), labeled with nn_g plain π-reads (150k reads in ~1 s; steps 1–2 of the proposal — pure-core TB solve on compete-refreshed states, no pinned reserve).
- **tb4g:** init tb3g, boundary nn_g, margin 0.15 on pure-core states. E = 3.497, steps 42.2 (connectivity up again), Soft-MC z = 0.38.
- **Mixed vs control (both cold distills of tb4g, identical recipe; scorer TB = tb4g for both dig evals):**

| Net | Dig nn-only (RecVal) | Runtime 1-ply, 2,000g | Stick 3hole read |
|---|---:|---:|---:|
| control clean (distill only) | 73.6% (2.295) | 467,897 (Goal 74.3%) | 0.913 |
| mixed clean (+15% fringe) | **81.3%** (2.480) | **495,097** (Goal 82.9%) | 0.284 |

- **Dig stage on tb4g** (harvest from tb4g+mixedclean → dig → polish = nn6): dig recovery 83.8% (RecVal 2.587), runtime **499,408** at 5,000g (Goal 86.6%) and **527,988** at 2-ply (500g, Goal 93.8%) — the pilot's best pairing. Stick reads for nn6 track tb4g in-TB and sit at 0.400 on 3hole (between mixed clean's 0.284 and control's 0.913; small-M oracle there is noisy).

**Interpretation:** step-3 persistence works as designed — fringe rows labeled by the prior-gen net carry dig competence through the distill bottleneck (+20pp of the clean0→gen1 gap recovered at the clean stage alone, with the dig stage then adding a further +2.5pp/+8k on the grounded anchor). Caveats: single fringe-frac point (0.15) tested; control received no dig stage (its dig-stage gain is inferred from Phase 3's +31k, not measured); dig evals within this phase share scorer tb4g, so the mixed-vs-control comparison is clean, but cross-phase dig percentages use different scorers.

## Phase 6 — Gamma sweep: fresh unscaled lineages at 0.975 and 0.965

**Question:** γ = 0.955 was inherited from L19 NNB and never bracketed for L18. With L18 topouts catastrophic for 18→29 scoring (Goal 86.6% at the incumbent), does a higher γ buy survival? **Answer:** yes on both candidates at pass-1 depth — 0.965 leads on score, 0.975 on Goal rate (table below), both beating the 0.955 incumbent. The earlier α-bootstrap 0.965 attempt (gen965/tb_g965 from Phase 2's screen) failed at the policy level and was replaced by fresh unscaled lineages for both candidates.

- **Screen (0.955 vs 0.965, same 3,000 boards, full-depth):** E(0.965)/E(0.955) = 1.233–1.260 per stratum (paired median 1.242, theoretical 1.266). Fitted bootstrap scales vs nn_g reads: α = 1.48 (clean) → 1.62 (wreck), decomposing as γ-ratio × nn_g's own 1.23 level depression. (The 0.975 screen leg was stopped after 0.965 per operator decision; its α was extrapolated, then not needed — see below.)
- **0.975 lineage (pass 1):** fresh solve with the unscaled γ=0.955 nn_g as boundary (margin 0.0 — already depressed, margin would only deepen it) → depressed fixed point E = 4.301 → cold distill → PPI labels under that distill (unscaled bootstrap) → gen975 → grounded solve (margin 0.35, stick-maxpos-sized) E = 5.539, post-stick mean gap +0.134 (gate pass) → mixed distill (dig 83.0% vs control 80.8%; runtime tied ~480k) → dig stage → **final975: 509,484 @5,000g, Goal 90.5%**, dig 90.5%.
- **0.975 pass 2 — dig stage aborted, TB sound:** PPI labels under final975 → gen975b, which *overvalues* its own policy by +0.56 core stick bias (labels are returns under the stronger final975 policy; the value-only student's greedy policy is weaker — standalone 357,578). The re-solve at margin 0.80 did **not** leap out globally (steps 45.2 healthy, E = 5.971) and tb_g975r2 paired with final975 benches 506,390 (Goal 89.3%, Hit 86.4%) — on par with tb_g975r1+final975. The collapse came downstream: mixedp2 distilled tb_g975r2 plus fringe rows labeled by the inflated gen975b (259,891, Goal 48.3%, Hit 40.7% at margin 0.05; 466,956 at margin 0.80 with gen975b itself), so the dig stage was skipped by gate. Lesson: check the *sign* of boundary bias on the stick before re-solving — an overvaluing PPI student mainly poisons downstream distills and pairings, even when the TB solve itself survives at a covering margin. Rank-augmented PPI (the known ordering fix) on tb_g975r2 is the documented retry path.
- **0.965 lineage (fresh, pass 1):** same unscaled process (fresh solve E = 3.887 depressed → distill → labels → gen965b, stick bias +0.201/maxpos +0.431 → grounded solve at margin 0.45, E = 4.446, post-stick gap −0.142 gate pass → mixed distill (dig 78.4%, 453,090 — *below* its control 472,509/80.0%: fringe labels from the overvaluing gen965b hurt here, unlike 0.955/0.975) → dig stage → **final965: 514,098 @5,000g, Goal 88.2%**, 2-ply 549,351 (500g, Goal 96.6%), dig 89.3%.

**Gamma readout (pass-1 vs pass-1, 1-ply):**

| γ | Final pairing | 5,000g score | Goal | 2-ply (500g) |
|---|---|---:|---:|---:|
| 0.955 (incumbent) | tb4g + nn6 | 499,408 | 86.6% | 527,988 (93.8%) |
| 0.965 | tb_g965r1 + final965 | **514,098** | 88.2% | **549,351** (96.6%) |
| 0.975 | tb_g975r1 + final975 | 509,484 | **90.5%** | not run |

Both higher-γ candidates beat the incumbent on score and Goal at pass-1 depth; 0.965 leads score, 0.975 leads Goal. Bracket is not closed: 0.975's pass 2 failed downstream of an overvaluing PPI student (tb_g975r2 itself is sound — see above; rank-augmented PPI is the known fix, untested here), and no candidate has had a 15M solve, a fringe-frac sweep, or a γ=0.98 probe.

## Appendix: all full-game benchmarks

Every `benchmark_20row` run from this pilot, in execution order. Unless noted: paired games, seed 30,000,000, L18 130-line cap, NES RNG, runtime margin 0.05, 1-ply hybrid. Standalone rows omit the TB (NN-only agent).

| # | Pairing | Games / mode | Score ± SE | Goal | TRT | TB Hit |
|---|---|---|---:|---:|---:|---:|
| **1** | **tb0 + clean0** | **2,000, 1-ply (5,000g confirm: 406,012)** | **409,445 ± 4,080** | **57.4%** | **65.2%** | **82.4%** |
| 2 | tb0 + nn0 | 2,000, 1-ply / 2-ply allOut | 387,353 / 388,226 | 51.6% / 49.7% | 65.0% / 66.3% | 80.6% / 80.8% |
| 3 | tb0 + dig0, tb0 + dig_rw4 (A/B pair) | 2,000, 1-ply | 388,549 / 388,756 | 52.9% / 51.5% | 64.9% | 80.6% / 80.5% |
| 4 | tb1 + nn0 | 2,000, 1-ply / 2-ply allOut | 379,372 / 382,260 | 47.8% / 47.3% | 66.1% / 67.6% | 81.4% / 82.2% |
| 5 | tb1 + clean1 | 2,000, 1-ply | 395,541 ± 4,247 | 52.8% | 64.7% | 78.7% |
| 6 | tb1 + nn1 | 2,000, 1-ply | 385,239 ± 4,118 | 54.7% | 61.1% | 72.7% |
| 7 | tb2 + nn1 | 2,000, 1-ply | 376,170 ± 4,176 | 51.7% | 61.3% | 72.7% |
| 8 | clean0 standalone | 2,000, NN-only | 373,195 ± 3,881 | 56.3% | 58.9% | — |
| **9** | **tb0 + gen1 (margin sweep 0.05→0.75)** | **2,000, 1-ply** | **130,008 @0.05 rising to 441,950 @0.65** | **13.2% → 66.7%** | **32.3% → 66.0%** | **7.7% → ~80%** |
| 10 | gen1 standalone | 2,000, NN-only | 376,942 ± 4,010 | 56.2% | 60.5% | — |
| 11 | tb1g + gen1 (margin sweep 0.20→0.50) | 2,000, 1-ply | 351,701 @0.20 rising to **433,914 @0.50** | 45.4% → 62.6% | 63.1% → 67.9% | 59.1% → 83.8% |
| **12** | **tb2g + gen1 (sweeps m0.05–0.35)** | **2,000 + 5,000, 1-ply** | **peak 441,209 @0.25 (2,000g); 434,340 @0.25 (5,000g); 376,733 @0.05 (5,000g)** | **62.5% peak** | **68.8% peak** | **82.3% peak** |
| 13 | tb2g + clean_g | 2,000, 1-ply, m0.05 | 464,590 ± 3,739 | 71.0% | 68.2% | 81.7% |
| **14** | **tb2g + nn_g** | **2,000 + 5,000, 1-ply, m0.05 (m0.09 similar)** | **495,242 / 494,651** | **82.0% / 82.2%** | **67.4% / 67.2%** | **80.7%** |
| **15** | **tb2g + nn_g** | **500, 2-ply allOut, m0.05** | **529,328 ± 4,153** | **93.4%** | **67.3%** | **80.4%** |
| **16** | **tb3g + nn_g** | **2,000 + 5,000, 1-ply, m0.05 (m0.09 similar)** | **500,413 / 498,134** | **83.0% / 82.9%** | **67.6% / 67.4%** | **82.4%** |
| **17** | **tb3g + nn_g** | **2,000, 2-ply allOut, m0.05** | **524,686 ± 2,305** | **93.6%** | **67.2%** | **81.9%** |
| 18 | nn_g standalone | 5,000, NN-only | 461,691 ± 1,859 | 82.7% | 61.1% | — |
| 19 | tb_g975r1 + final975 | 2,000 + 5,000, 1-ply, m0.05 | **507,211 / 509,484** | **89.8% / 90.5%** | **66.5% / 66.4%** | **86.9%** |
| 20 | tb_g975r1 + mixedclean_g975 | 2,000, 1-ply, m0.05 | 479,264 ± 3,308 | 80.0% | 66.6% | 86.6% |
| 21 | tb_g975r1 + control_g975 | 2,000, 1-ply, m0.05 | 481,315 ± 3,175 | 80.4% | 66.1% | 86.4% |
| 22 | tb_g975r2 + mixedp2 (failed lineage) | 2,000, 1-ply, m0.05 | 259,891 ± 3,322 | 48.3% | 38.4% | 40.7% |
| 23 | tb_g965r1 + final965 | 2,000 + 5,000, 1-ply, m0.05 | **516,502 / 514,098** | **89.2% / 88.2%** | **67.9% / 67.9%** | **82.8%** |
| 24 | tb_g965r1 + mixedclean_g965 | 2,000, 1-ply, m0.05 | 453,090 ± 3,773 | 68.8% | 67.0% | 78.6% |
| 25 | tb_g965r1 + control_g965 | 2,000, 1-ply, m0.05 | 472,509 ± 3,659 | 74.4% | 68.0% | 83.9% |
| **26** | **tb_g965r1 + final965** | **500, 2-ply allOut, m0.05** | **549,351 ± 3,395** | **96.6%** | **70.0%** | **85.7%** |
| 27 | tb_g965 (α lineage, superseded) + gen965 | 2,000, 1-ply, m0.05/m0.15 | 283,518 / 376,297 | 44.4% / 57.8% | 47.9% / 59.8% | 31.5% / 56.8% |
| 19 | tb4g + control clean | 2,000, 1-ply, m0.05 | 467,897 ± 3,600 | 74.3% | 66.4% | 82.0% |
| 20 | tb4g + mixedclean | 2,000, 1-ply, m0.05 | 495,097 ± 3,066 | 82.9% | 66.9% | 82.6% |
| **21** | **tb4g + nn6 (mixedpolish)** | **2,000 + 5,000, 1-ply, m0.05** | **503,415 / 499,408** | **86.9% / 86.6%** | **66.1% / 66.0%** | **81.6% / 81.4%** |
| **22** | **tb4g + nn6** | **500, 2-ply allOut, m0.05** | **527,988 ± 4,194** | **93.8%** | **67.1%** | **82.2%** |

Rows 9, 11, and 12 are the level-mismatch margin sweeps: gen1's grounded levels sit ~0.5 above tb0 (shrinking to ~0.2 above tb2g), so each pairing has an optimal compensating runtime margin; the scale-matched pairings play best at the standard 0.05.

## Conclusions

1. **A warped anchor cannot be healed by looping through it.** When the TB uniformly undervalues boards (measured here by oracle−TB ≈ +0.5), every Bellman-teacher round re-encodes the warp — on crisis strata it amplifies it (3hole error compounded 0.71 → 1.96 over two rounds). The cliff Δ pinned at ≈ −1.3 burn-units regardless of rounds or rank weight.
2. **Digging works iff the anchor is grounded.** Same recipe, same states: −22k/−11.7pp from tb0, +31k/+4.6pp from tb2g. Check anchor quality with a stick oracle gap *before* dig training; a uniform oracle−TB gap anywhere near 0.5 Teq means stop and ground first.
3. **Playout labels break the echo.** One PPI generation (h=80, warm, value-only) produced a net whose levels match realized returns (bias ≈ 0 vs −0.47) and whose dig recovery jumped 20pp, at ~15 min of labeling. The remaining bias after grounding is margin-shaped: solver margin should be sized from stick-calibrated error (~0.1 → m≈0.3), not label valMAE.
4. **Rank weight on echo targets is a dead knob** (measured nil effect, rw 1.5→4.0). Rank targets must come from realized sibling returns to matter — consistent with the playout plan's control experiment (echo-rank 31.2% vs reality-rank 50.0% recovery).
5. **The salvageable loop:** biased/cheap TB → playout gen-1 (grounded levels, clean ordering) → re-solve TB with gen-1 boundary at stick-calibrated margin → mixed clean distill (TB decisions + fixed fringe subset at prior-gen reads) → U2 dig curriculum on the grounded TB → (optionally iterate PPI gens with rank groups). Total wall time here was ~1 h50 m including diagnostics for Phases 1–3; the Phase 5 mixed iteration adds ~1 h.
6. **Fringe diversity belongs in training data, not TB slots.** An 800k stratified reserve pinned inside the TB bought ~+3.5k runtime and +1.7pp hit (Phase 4) at the cost of 16% of core slots, because disconnected fringe values are boundary-priced anyway. The same fixed 150k subset as a distillation supplement (prior-gen plain π-reads at ~15% weight) instead bought +27k runtime and +7.7pp dig recovery at the clean stage alone (Phase 5) — persistence is a training-data property, and it works. Caveat from Phase 6: at γ=0.965 the same recipe *hurt* (−19k vs control) when the fringe labeler (gen965b) overvalued fringe boards — fringe labels inherit the labeler net's bias sign.
7. **γ is a real lever, and fresh unscaled lineages beat α-bridges.** Both unscaled-boundary candidates beat the 0.955 incumbent at pass-1 depth (0.965: 514,098, Goal 88.2%; 0.975: 509,484, Goal 90.5%; incumbent: 499,408, Goal 86.6%). The α-bootstrap candidate at 0.965 failed at the policy level (standalone 362,588; TB claims exceeded realized returns by ~1.8 Teq at empty) — value-only training through a scale shift damages ordering. And a PPI student that *overvalues* its own policy (+0.56 stick bias) poisons the next TB solve even at margin 0.80: check bias sign on the stick before every grounded re-solve.

## Artifacts

- Solver flag `--boundary-allow-cross-level` (NNB-only, loud warning) in `experimental/das_tablebase/solve_20row.cpp`; L18 parametrization of `nnb_oracle_prober.cpp` and `nnb_playout_labeler.cpp`; level derivation + mixed TB-distill mode in `nnb_label_trainer.cpp`.
- Runbook: `experimental/das_tablebase/run_dec10_l19bound_nnb_l18_pilot.sh`.
- All TBs/nets/teachers/labels/logs under `experimental/das_tablebase/data/l18_nnb/dec10_*`; stick logs in `logs/stick_*.log`; linear fit, feature dump, stratify, read-dump, and subset-selection scripts were run from scratch space (not committed).

## Open follow-ups (not done here)

- PPI gen-2 with rank groups (rw=4, uncertainty-aware temperature) and a freshly harvested dig suite for honest dig evaluation (gen1's suite was in its training pool). At γ=0.975 this is also the hypothesized fix for the failed pass-2 anchor (gen975b overvaluation) — untested.
- Fringe-frac sweep for mixed distillation (0.15 tested at three γs; try 0.30 and a rotating-supplement variant), plus a control dig stage for full attribution of the Phase 5 dig gain.
- γ decision between 0.965 (score-optimal) and 0.975 (Goal-optimal) needs a fixed-anchor 0.975 pass 2 (rank-augmented PPI) and/or a 0.98 probe, then 15M scale-up of the winner. Lower-margin / 15M solves also address the remaining margin-and-coverage gap (Hit still ~82–87% vs the 94.5% refresh trigger at 15M-class coverage).
