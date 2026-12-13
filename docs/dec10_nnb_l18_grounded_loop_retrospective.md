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
| 19 | fringe150k (state set) | Fixed 150k stratified subset selected once from candidate pools (tall-holed 37.5k, mid-holed 37.5k, tall-clean 28k, wreck/low-label/fringe redistribution; stick excluded); labels = nn_g plain π-reads | 150,000 boards, 150k read labels (reads in ~1 s) |
| 20 | r4core states (state set) | Pure on-policy compete refresh from r3g states (tb3g+nn_g rollouts, ε=0.08, oversample to 6M qualified then trim to cap; no pinned reserve) | 5,000,000 boards (prior kept 3.73M, new 1.27M, sibFill 265k); avgMaxH 8.40, holes>0 39.3% |
| 21 | tb4g | Init tb3g, boundary nn_g, margin 0.15, on r4core states (warmMatched 3.73M) | E = 3.497, steps 42.2, Soft-MC z = 0.38 |
| 22 | mixedclean | Cold mixed distill of tb4g: 521,518 TB decisions (w=1.082) + 142,500 fringe rows at nn_g π-reads (w=0.699, fringe share 0.15), 35 ep | tb4g+mixedclean 495,097; dig 81.3% (RecVal 2.480) |
| 23 | control clean (r4g_clean) | Cold distill of tb4g only (distill-only A/B control), 519,387 decisions, 35 ep | valMAE 0.0272, Messy p95 +0.075; tb4g+control 467,897; dig 73.6% |
| 24 | mixeddig | Warm from mixedclean, teacher from (tb4g, mixedclean), 12k seed 63M, out-margin 0.10, frac 0.15, 20 ep | valMAE 0.0305, Messy p95 +0.087, OutOfTbVal top1 79.2% |
| 25 | nn6 (mixedpolish) | Polish of mixeddig, frac 0.10, 20 ep | valMAE 0.0303, Messy p95 +0.078; tb4g+nn6 **499,408** (5,000g, Goal 86.6%); 2-ply 527,988 (500g); dig 83.8% |
| 26 | tb_g975r0 | Fresh γ=0.975 solve, boundary nn_g unscaled (γ=0.955 net, margin 0.0), init tb4g, pure-core r4core states | E = 4.301 (depressed fixed point), steps 55.1 |
| 27 | clean_g975r0 | Cold distill of tb_g975r0, 600k decisions, 35 ep | valMAE 0.0454, Messy p95 +0.134; pool walker/bootstrap for PPI labels |
| 28 | gen975 | Warm from clean_g975r0 on γ=0.975 playout labels (clean_g975r0 walker, unscaled bootstrap, h=80), value-only | stick core MAE 0.31, bias −0.275 vs own-policy oracle |
| 29 | tb_g975r1 | Init tb_g975r0, boundary gen975, margin 0.35 (stick-maxpos-sized) | E = 5.539, steps 47.8; post-stick mean gap +0.134 (gate pass) |
| 30 | mixedclean_g975 | Cold mixed distill of tb_g975r1 + fringe150k at gen975 reads (15%) | tb_g975r1+mixed 479,264; dig 83.0% |
| 31 | control_g975 | Cold distill of tb_g975r1 only (A/B control) | valMAE 0.0356; 481,315; dig 80.8% |
| 32 | mixeddig_g975 | Warm from mixedclean_g975, teacher from (tb_g975r1, mixedclean), 12k, frac 0.15, 20 ep | valMAE 0.0393 |
| 33 | final975 (mixedpolish) | Polish of mixeddig_g975, frac 0.10, 20 ep | valMAE 0.0378; tb_g975r1+final975 **509,484** (5,000g, Goal 90.5%); dig 90.5% |
| 34 | gen975b | Warm from final975 on pass-2 playout labels (final975 walker, γ=0.975 unscaled) | stick bias +0.56 vs own-policy oracle (overvalues) |
| 35 | tb_g975r2 | Init tb_g975r1, boundary gen975b, margin 0.80 | E = 5.971, steps 45.2 — inflated anchor (post-stick mean gap −0.321); lineage abandoned, no dig stage |
| 36 | mixedp2 (failed) | Mixed distill of tb_g975r2 + fringe at gen975b reads | tb_g975r2+mixedp2 259,891 (Goal 48.3%); dig 60.4% — do not use |
| 37 | tb_g965r0 | Fresh γ=0.965 solve, boundary nn_g unscaled (margin 0.0), init tb4g, r4core states | E = 3.887 (depressed), steps 48.4 |
| 38 | clean_g965r0 | Cold distill of tb_g965r0, 600k decisions, 35 ep | valMAE 0.0341; pool walker/bootstrap for PPI labels |
| 39 | gen965b | Warm from clean_g965r0 on γ=0.965 playout labels (unscaled bootstrap), value-only | stick core MAE 0.201, bias +0.201, maxpos +0.431 |
| 40 | tb_g965r1 | Init tb_g965r0, boundary gen965b, margin 0.45 (stick-maxpos-sized) | E = 4.446, steps 42.4; post-stick mean gap −0.142 (gate pass) |
| 41 | mixedclean_g965 | Mixed distill of tb_g965r1 + fringe150k at gen965b reads (15%) | 453,090 (Goal 68.8%); dig 78.4% |
| 42 | control_g965 | Cold distill of tb_g965r1 only (A/B control) | valMAE 0.0279; 472,509 (Goal 74.4%); dig 80.0% |
| 43 | mixeddig_g965 | Warm from mixedclean_g965, teacher from (tb_g965r1, mixedclean), 12k, frac 0.15, 20 ep | valMAE 0.0312 |
| 44 | final965 (mixedpolish) | Polish of mixeddig_g965, frac 0.10, 20 ep | valMAE 0.0317, Messy p95 +0.080; tb_g965r1+final965 **514,098** (5,000g, Goal 88.2%); 2-ply 549,351 (500g, Goal 96.6%); dig 89.3% |
| 45 | gen975c (rank retry) | Warm final975 on pass-2 labels + rank groups (rw=4, 100 ep) | stick bias +0.784, standalone 322,055 — failed gate, do not use |
| 46 | sweepA–D (PPI config sweep) | Warm final975 on pass-2 labels: A value-only lr3e-4, B value-only lr1e-3, C rank1.5 lr1e-3, D rank4 lr3e-4 (all 20 ep) | standalone 364,656 / 321,710 / 411,583 / 397,324 — all failed gate |
| 47 | gen975d (h8+rank) | Warm final975 on h=8 labels + rank groups (rw=4, 150 ep) | stick bias −0.487, standalone 398,796; dig 83.9% (held-out suite) — failed gate |
| 48 | gen975d2 (proximal) | Warm final975 on h=8 labels + rank (rw=4, lr3e-4 × 20 ep) | stick bias −1.29, standalone 494,489 (≈ final975; policy preserved, values lag) |
| 49 | gen975e (mixed-anchor) | Warm final975, mixed trainer: tb_g975r1 decisions (85%) + h=8 labels (15%), lr3e-4 × 20 ep | stick bias −0.929, standalone 452,017 — failed gate |
| 50 | gen975f (proximal gen 2) | Warm gen975d2 on h=8 labels under gen975d2 + rank (lr3e-4 × 20 ep) | stick bias −1.105, standalone 465,872 — failed gate; PPI refinement abandoned |
| 51 | gen975g (imitation) | Warm final975 on pass-2 h=80 labels + rank-source=net groups (rw=4, 100 ep) | stick bias −0.171, maxpos −0.006, standalone 448,913; dig 86.3% (held-out suite) |
| 52 | tb_g975r3 | Init tb_g975r2, boundary gen975g, margin 0.15, r4core states | E = 6.433, steps 39.6, Soft-MC z = 0.84; post-stick mean gap +0.103 (gate pass) |
| 53 | mixedclean_r3 | Cold mixed distill of tb_g975r3 + fringe150k at gen975g reads (15%) | tb_g975r3+mixedclean 517,514 (2,000g, Goal 88.9%); dig 90.6% |
| 54 | mixeddig_r3 | Warm from mixedclean_r3, teacher from (tb_g975r3, mixedclean_r3), 12k seed 67M, frac 0.15, 20 ep | valMAE 0.0301, Messy p95 +0.082 |
| 55 | final975b (mixedpolish) | Polish of mixeddig_r3, frac 0.10, 20 ep | valMAE 0.0288, Messy p95 +0.081; tb_g975r3+final975b **529,936** (5,000g, Goal 92.5%); 2-ply 546,990 (500g); dig 93.2% |
| 56 | r5core states (state set) | Pure on-policy compete refresh from r4core states (tb_g975r3+final975b rollouts, ε=0.08, oversample to 6M qualified then trim; no pinned reserve) | 5,000,000 boards (prior kept 3.71M, new 1.29M, sibFill 290k); avgMaxH 8.15, holes>0 34.8% |
| 57 | tb_g975r4 | Init tb_g975r3, boundary gen975g, margin 0.15, on r5core states | E = 6.440, steps 41.8, Soft-MC z = 0.34 — flat vs tb_g975r3 (plateau at this boundary/margin/coverage) |
| 58 | mixedclean_r4 | Cold mixed distill of tb_g975r4 + fringe150k at gen975g reads (15%) | tb_g975r4+mixedclean 519,405 (2,000g, Goal 89.6%); dig 90.2% |
| 59 | mixeddig_r4 | Warm from mixedclean_r4, teacher from (tb_g975r4, mixedclean_r4), 12k seed 69M, frac 0.15, 20 ep | valMAE 0.0313, Messy p95 +0.087 |
| 60 | final975c (mixedpolish) | Polish of mixeddig_r4, frac 0.10, 20 ep | valMAE 0.0298, Messy p95 +0.081; tb_g975r4+final975c **528,517** (5,000g, Goal 92.6%); 2-ply 546,103 (500g); dig 93.6% |
| 61 | tb_g975r5 | Margin probe: init tb_g975r4, boundary gen975g, margin 0.05 (vs 0.15), on r5core states | E = 6.519 (+0.079 vs r4), steps 40.4 (no collapse), Soft-MC z = 0.69 |
| 62 | mixedclean_r5 | Cold mixed distill of tb_g975r5 + fringe150k at gen975g reads (15%) | tb_g975r5+mixedclean 519,589 (2,000g, Goal 89.1%); dig 90.8% |
| 63 | mixeddig_r5 | Warm from mixedclean_r5, teacher from (tb_g975r5, mixedclean_r5), 12k seed 70M, frac 0.15, 20 ep | valMAE 0.0294, Messy p95 +0.074 |
| 64 | final975d (mixedpolish) | Polish of mixeddig_r5, frac 0.10, 20 ep | valMAE 0.0296, Messy p95 +0.072; tb_g975r5+final975d **532,435** (5,000g, Goal 93.5%); 2-ply 551,613 (500g, Goal 97.2%); dig 93.0% |
| 65 | tb_g985r0 | Fresh γ=0.985 solve, boundary nn_g unscaled (margin 0.0), init tb_g975r5, r5core states | E = 4.961 (depressed), steps 63.1, Soft-MC z = 1.48 |
| 66 | clean_g985r0 | Cold distill of tb_g985r0, 600k decisions, 35 ep | valMAE 0.0644; pool walker/bootstrap for PPI labels; standalone 376,089 |
| 67 | gen985 | Warm from clean_g985r0 on γ=0.985 playout labels (h=100, unscaled bootstrap), value-only | label-valMAE 0.42; standalone 272,898 (policy damaged, reads fit walker returns); used as tb_g985r1 boundary |
| 68 | gen985b-prox (failed) | Proximal retrain of gen985 (lr3e-4 × 20 ep) on same labels | standalone 324,442 — failed gate, do not use |
| 69 | tb_g985r1 | Init tb_g985r0, boundary gen985, margin 0.80 (audit-B p95pos-sized), r5core states | E = 7.104, steps 57.0 |
| 70 | tb_g985r2 | Init tb_g985r1, boundary gen985, margin 0.15 (conditional second solve) | E = 7.621, steps 54.9; post-stick mean gap +0.234 (gate pass) |
| 71 | mixedclean_985r2 | Cold mixed distill of tb_g985r2 + fringe150k at gen985 reads (15%) | tb_g985r2+mixedclean 471,566 (2,000g, Goal 84.8%); dig 83.4% |
| 72 | final985b (mixedpolish) | Dig stage on tb_g985r2 (harvest seed 71M → dig frac 0.15 → polish frac 0.10) | valMAE 0.0494, Messy p95 +0.136; tb_g985r2+final985b 497,137 (2,000g, Goal 94.4%, TRT 62.5%); dig 92.1% — adjusted metric ≈922k, below γ=0.975 |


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
- **0.975 pass 2 — dig stage aborted, TB sound:** PPI labels under final975 → gen975b, which *overvalues* its own policy by +0.56 core stick bias (labels are returns under the stronger final975 policy; the value-only student's greedy policy is weaker — standalone 357,578). The re-solve at margin 0.80 did **not** leap out globally (steps 45.2 healthy, E = 5.971) and tb_g975r2 paired with final975 benches 506,390 (Goal 89.3%, Hit 86.4%) — on par with tb_g975r1+final975. The collapse came downstream: mixedp2 distilled tb_g975r2 plus fringe rows labeled by the inflated gen975b (259,891, Goal 48.3%, Hit 40.7% at margin 0.05; 466,956 at margin 0.80 with gen975b itself), so the dig stage was skipped by gate. Lesson: check the *sign* of boundary bias on the stick before re-solving — an overvaluing PPI student mainly poisons downstream distills and pairings, even when the TB solve itself survives at a covering margin. (Rank-augmented PPI was subsequently tested as the retry and also failed — see Phase 7; the recovery path is a mixed distill on tb_g975r2 with final975 fringe labels.) **Recovery (same night):** tb_g975r2 was re-solved with the policy-imitation net gen975g as boundary (margin 0.15, stick-calibrated) → tb_g975r3 (E = 6.433, post-stick mean gap +0.103) → mixed distill with gen975g fringe reads (dig 90.6%, 517,514 @2,000g at the clean stage) → dig stage → **final975b: 529,936 @5,000g, Goal 92.5%**, 2-ply 546,990 (500g). The sound TB plus a calibrated boundary recovered pass 2 without any new PPI student.
- **0.965 lineage (fresh, pass 1):** same unscaled process (fresh solve E = 3.887 depressed → distill → labels → gen965b, stick bias +0.201/maxpos +0.431 → grounded solve at margin 0.45, E = 4.446, post-stick gap −0.142 gate pass → mixed distill (dig 78.4%, 453,090 — *below* its control 472,509/80.0%: fringe labels from the overvaluing gen965b hurt here, unlike 0.955/0.975) → dig stage → **final965: 514,098 @5,000g, Goal 88.2%**, 2-ply 549,351 (500g, Goal 96.6%), dig 89.3%.
- **0.985 lineage (fresh, pass 1 — rejected on adjusted metric):** same unscaled process at γ=0.985 (depressed solve E = 4.961 → distill → h=100 labels → gen985, whose standalone policy collapsed to 272,898 vs walker 376,089 — value-only fitting at this scale churns ordering — but whose *reads* fit walker returns, valMAE 0.42) → grounded solve at margin 0.80 (audit-B p95pos-sized) E = 7.104 → conditional second solve at margin 0.15 (post-stick gap still +0.717) E = 7.621, gap +0.234 gate pass → mixed distill (dig 83.4%, 471,566) → dig stage → **final985b: 497,137 @2,000g, Goal 94.4%, TRT 62.5%**, dig 92.1%. Highest Goal% of any candidate, but adjusted metric (score₁₃₀ + 450k×Goal% ≈ 922k) trails γ=0.975 (≈953k): at γ=0.985 realized E grows slower than theoretical, burn cost falls to 0.081 Teq/line, and the fixed point trades Tetrises for survival past the adjusted-metric optimum. Proximal retraining of gen985 (gen985b-prox, standalone 324,442) also failed its gate. γ=0.98 (between the 0.975 peak and this point) is the only untested bracket point.

**Gamma readout (pass-1 vs pass-1, 1-ply):**

| γ | Final pairing | 5,000g score | Goal | 2-ply (500g) |
|---|---|---:|---:|---:|
| 0.955 (incumbent) | tb4g + nn6 | 499,408 | 86.6% | 527,988 (93.8%) |
| 0.965 | tb_g965r1 + final965 | **514,098** | 88.2% | **549,351** (96.6%) |
| 0.975 | tb_g975r1 + final975 | 509,484 | **90.5%** | not run |
| 0.975 (pass-2 recovery) | tb_g975r3 + final975b | **529,936** | **92.5%** | 546,990 (95.6%) |
| 0.975 (margin probe + refresh) | tb_g975r5 + final975d | **532,435** | **93.5%** | **551,613** (97.2%) |

Both higher-γ candidates beat the incumbent on score and Goal at pass-1 depth; 0.965 leads score, 0.975 leads Goal. The 0.975 pass-2 recovery (imitation boundary on tb_g975r2) then reached 529,936 / Goal 92.5%, leading both metrics — but at pass-2 depth vs 0.965's pass-1, so the γ decision still needs a matched-depth 0.965 pass 2. No candidate has had a 15M solve, a fringe-frac sweep, or a γ=0.98 probe.

**0.975 margin probe + refresh (r5):** frontier audits of the three finals (v2 audit, hybrid oracle) showed faithful distills (fidelity +0.02…+0.05) of anchors depressed −0.56…−0.71, with B-stratum positive tails negative everywhere (stability headroom). Re-solving at margin 0.05 (was 0.15) lifted E by only +0.079 (6.440 → 6.519, steps 40.4 — no cash-out), and the ensuing refresh iteration (r5core states → mixed distill → dig) tied the r3 pairing within noise at the clean stage (519,589) before the dig stage brought final975d to **532,435 @5,000g, Goal 93.5%** (adjusted metric score₁₃₀ + 450k×Goal ≈ 953k, vs 946k for final975b, 911k for final965, 889k for the 0.955 incumbent). At 5M with this boundary the γ=0.975 pipeline is converged in E, steps, and runtime; remaining levers are coverage (15M), γ (0.98 probe), and margin/coverage interaction — not more rounds at this scale. (Operator decision: probe γ=0.98 from a fresh lineage next; 15M scale-up deferred until γ settles.)

**0.975 refresh iteration (r4, plateau check):** a pure-core state refresh (compete from r4core under tb_g975r3+final975b) + re-solve at the same boundary/margin (gen975g, m=0.15) converged flat (E = 6.440 vs 6.433, steps 41.8), and the ensuing mixed distill + dig stage (final975c) tied the r3 pairing within noise (528,517 @5,000g, Goal 92.6%; 2-ply 546,103 @500g). At 5M with this boundary/margin the γ=0.975 pipeline is converged; further gains need a different lever (15M coverage, lower solver margin, or a better boundary), not more rounds.

### First attempt at γ = 0.985 (Dec 11 evening — superseded, fresh restart planned)

Sequence (registry rows 65–72): depressed solve tb_g985r0 (nn_g boundary unscaled, margin 0.0, init tb_g975r5, r5core states) E = 4.961 → clean_g985r0 distill (valMAE 0.0644, standalone 376,089 walker) → h=100 labels (M=48; A 12,500 boards incl. 500 dig-suite boards, B 12,000) → gen985 value-only (label-valMAE 0.42, standalone collapsed to 272,898 while reads fit walker returns) → gen985b-prox failed (324,442) → audit-v2 → tb_g985r1 at margin 0.80, E = 7.104 → stick gap +0.717 (gate exceedance) → conditional tb_g985r2 at margin 0.15, E = 7.621, gap +0.234 → mixedclean_985r2 (471,566 @2,000g, Goal 84.8%, dig 83.4%) → harvest/dig/polish → final985b (497,137 @2,000g, Goal 94.4%, TRT 62.5%).

What went wrong:

- **Boundary/walker mismatch chain:** the policy-collapsed gen985 was used as both solver boundary and fringe labeler; the proximal retry also failed, and no calibrated replacement boundary was sought (contrast the γ=0.975 recovery via the imitation net gen975g).
- **Ad-hoc margin regime:** 0.0 → 0.80 → 0.15 across three solves, the last conditional on a failed stick gate. No pre-registered margin rule or convergence criterion; the loop was never iterated to a stability check, so whether this lineage has a stable fixed point is unknown.
- **State mismatch persisted:** r5core states (generated under the γ=0.975 policy tb_g975r3+final975b) were reused for every 0.985 solve and never refreshed under a 0.985 policy.
- **Label hygiene:** label half A included dig-suite boards in the training pool (the gen1 contamination pattern), so suite dig numbers for gen985-derived nets are optimistic.
- **Weak clean stage masked by dig rescue:** mixedclean scored only 471,566/dig 83.4%; dig+polish added +25.6k to reach final985b, which was never confirmed at 5,000g.
- **Measurement/logging failures:** gen985 training and bench/dig outputs were stdout-only (wrapper logs empty); copied r4 bench values (519,405 / dig 90.2%) entered this doc for mixedclean_985r2 and were corrected only on after-midnight re-bench.
- **Confounded conclusion:** γ=0.985 economics (TRT 62.5%, burn cost 0.081, adjusted ≈922k < γ=0.975 ≈953k) cannot be separated from pipeline instability in this attempt — treat the rejection as provisional pending the fresh restart.

Status: superseded. A fresh attempt will be run under a pre-registered protocol (audit-gated boundary/margin, on-policy states, persisted bench logs, explicit convergence criteria); these artifacts are retained for comparison only.

### Second attempt at γ = 0.985 — fresh restart (Dec 12, after midnight)

Process record only (no analysis yet). All runs: NNB L18, NES RNG, γ=0.985 PerLine unless noted, 8 threads, outputs persisted under `experimental/das_tablebase/data/l18_nnb/logs/`. Artifact prefix `dec10_18stat_nnb_l19bound_g955_5m_` omitted below.

**Step 1 — scaffolding solve + clean distill (health-check pause).** Solve `tb_g985f0`: boundary = gen975g imitation net (`…_gen975g_imit.nn.bin`, γ=0.975-calibrated, empty read 6.157) at margin 0.0/scale 1.0, init `tb_g975r5` (scale 1.0), states `dec10_r5core.states.bin` (5M). Converged in 621s: E[V(0)] = 7.317061, maxV 8.051878, residual 1.664e-06; Soft-MC (10,000g, seed 90,000,000) mean 7.312278 ± 0.013831, z = 0.35, steps 58.10. Clean distill `clean_g985f0`: cold distill of tb_g985f0, 600,000 decisions (11,252 games sampled), 35 epochs, lr 2e-3/min-lr 1e-4, danger-eps 0.35, seed 73,000,000, selectBest=1. Final valMAE 0.0462, top1 90.78%; Cal All bias −0.0086/MAE 0.0462/p95 +0.0924, Cal Messy bias −0.0170/MAE 0.0632/p95 +0.1250; OOD empty read 7.3163. Health checks: dig-suite eval (γ=0.985 suite, scorer tb_g985f0, NN-only, seed 50,000,000) RecoveryVal 5.0865 ± 0.0848, Recovered(V≥2.0) 73.30% ± 1.38%; standalone bench (2,000g, seed 30,000,000) 403,598 ± 3,581, Goal 67.15%, TRT 58.97%.

**Step 2 — PPI.** Labels (`logs/labels_g985f.tsv`, 12,000 boards): walker/bootstrap `clean_g985f0`, board source `experimental/das_tablebase/data/l18/nov28_18stat_nb_g975_5m_r2.states.bin`, per-stratum 2,000 × 6 (clean_low/clean_mid/clean_tall/one_hole/multi_hole/wreck), dig suite excluded, M=48, h=100, ε=0, safety-margin 0.05, bootstrap-scale 1.0, seed 424242. Student `gen985f`: warm from clean_g985f0, value-only label training, 100 epochs, lr 1e-3, seed 73000001 (train 11,400 / val 600 samples; ep100 valMAE 0.4179). Gates: standalone 325,920 ± 3,447, Goal 58.00%, TRT 48.21%; dig eval (scorer tb_g985f0) RecoveryVal 5.2059 ± 0.0840, Recovered 75.20% ± 1.39%; stick probe (`logs/stick_gen985f.log`; TB tb_g985f0, oracle = gen985f own-policy, M=1000): clean_H0 tb 7.317 / gen985f 8.415 / clean_g985f0 7.316 / oracle 9.280 ± 0.090; clean_H0–H12 read−oracle bias −0.765, MAE 0.765, maxpos −0.437; f7 boards bias −0.767. Frontier audit v2 (`logs/audit2_gen985f.tsv`; hybrid, minH=80, plays=128, TB tb_g985f0 bootstrap; header γ=0.9850, E0=7.317, readEmpty=8.415): A_clean_intb bias +3.369/p95 +3.989, B_onestep_out bias +1.744/p95 +3.326/MAE 1.957, C_deep bias +2.435/p95 +3.443 (read−label).

**Step 3A — PPI path re-solve.** `tb_g985f1`: init tb_g985f0, boundary gen985f at margin 0.15/scale 1.0, states r5core. Converged in 687s: E[V(0)] = 8.847064, maxV 9.408667, residual 5.913e-07; Soft-MC mean 8.834539 ± 0.010521, z = 1.19, steps 50.75.

**Step 3B — dig path.** Teacher harvest (`…_g985f0_teacher.bin`): tb_g985f0 + clean_g985f0, 12,000 decisions, seed 72,000,000, tier2-ply3-k2=3, out-margin 0.05 (2,244 games, 258,683 moves, 561s; tiers T1/T2/T3 = 3600/3600/4800). Dig net `dig985f0` (`…_g985f0_dig.nn.bin`): warm from clean_g985f0, guide clean_g985f0, rollout-margin 0.05, out-of-tb-frac 0.15, rank-source bellman, val-mod 12, 20 epochs, lr 4e-4/min-lr 2e-5, seed 73000002. Ep20 valMAE 0.0505, top1 90.06%; Cal Messy bias −0.0107/MAE 0.0650/p95 +0.1441; OOD empty 7.3148. Dig eval (scorer tb_g985f0): RecoveryVal 5.4732 ± 0.0810, Recovered 78.50% ± 1.36%. Standalone: 440,972 ± 2,967, Goal 79.00%, TRT 59.23%. Re-solve `tb_g985f2`: init tb_g985f0, boundary dig985f0 at margin 0.15/scale 1.0, states r5core. Converged in 608s: E[V(0)] = 7.556308, maxV 8.283669, residual 5.135e-06; Soft-MC mean 7.530097 ± 0.013153, z = 1.99, steps 55.27.

**Step 4 — re-solve comparison (2,000g, seed 30,000,000, margin 0.05, 1-ply).** tb_g985f0+clean_g985f0: 444,809 ± 3,284, Goal 74.10%, TRT 62.23%, Hit 87.32%. tb_g985f1+clean_g985f0: 449,863 ± 3,455, Goal 73.35%, TRT 64.00%, Hit 87.30%. tb_g985f2+clean_g985f0: 452,885 ± 3,291, Goal 76.15%, TRT 63.07%, Hit 88.80%. tb_g985f1+gen985f: 475,827 ± 3,048, Goal 82.50%, TRT 64.21%, Hit 86.65%. tb_g985f2+dig985f0: 475,262 ± 2,803, Goal 85.30%, TRT 62.86%, Hit 88.98%. Post-solve stick probes (M=1000, oracle = respective boundary net own-policy): tb_g985f1 clean_H0 tb 8.847 / gen985f 8.415 / oracle 9.280 ± 0.090, clean_H0–H12 mean oracle−TB gap +0.455 (min +0.216, max +0.660), f7 +0.418; tb_g985f2 clean_H0 tb 7.556 / dig985f0 7.315 / oracle 10.161 ± 0.078, clean_H0–H12 mean gap +2.387 (min +2.154, max +2.605), f7 +2.427. Logs: `solve_g985f0.log`, `distill_g985f0.log`, `digeval_g985f0_clean.log`, `bench_g985f0_clean_standalone.log`, `label_g985f.log`, `gen_g985f_train.log`, `bench_gen985f_standalone.log`, `digeval_gen985f.log`, `stick_gen985f.log`, `audit2_gen985f.log/.tsv`, `solve_g985f1.log`, `harvest_g985f0.log`, `dig_g985f0.log`, `digeval_g985f0_dig.log`, `bench_g985f0_dig_standalone.log`, `solve_g985f2.log`, `bench_*_recheck.log`, `stick_g985f1_post.log`, `stick_g985f2_post.log`.

### Second attempt at γ = 0.985 — loop 2 continuation (process record)

Non-PPI loop on Path A (`tb_g985f1`): mixed distill → dig → polish → re-solve.

- **Mixed distill** (`mixedclean_g985f1`, cold): TB decisions + fringe150k at gen985f reads (frac 0.15), 35 epochs. Standalone 411,992 (Goal 70.9%); dig 77.0%; pairing with tb_g985f1: 483,851 (Goal 84.7%).
- **Dig** (`mixeddig_g985f1`): teacher harvest (seed 73,000,004, 12,000 decisions), warm training (frac 0.15, 20 epochs). Standalone 450,342 (Goal 84.9%); dig 82.3%; pairing 504,942 (Goal 93.5%). Empty-board read 8.846 vs TB E 8.847.
- **Polish** (`mixedpolish_g985f1`): same teacher, frac 0.10, 20 epochs. Standalone 454,633 (Goal 85.4%); dig 82.8%; pairing 506,114 @2,000g (Goal 92.6%) and 505,636 @5,000g (Goal 92.5%).
- **Stick gate (polish net):** core bias −1.887 vs own-policy oracle, maxpos −1.628 (never overvalues on core boards); oracle−TB gap +1.916.
- **Re-solve** (`tb_g985f3`, boundary = polish net @ margin 0.05, init tb_g985f1, r5core states): E[V(0)] 8.993 (tb_g985f1: 8.847), steps 49.3, Soft-MC z = 0.41 PASS. Pairing with polish: 505,636 @2,000g / 503,879 @5,000g, Goal ~92% — tied with tb_g985f1.
- **Post-solve stick:** core oracle−TB gap +1.773 (was +1.916 on tb_g985f1).
- **2-ply allOut (500g, margin 0.05):** tb_g985f1+polish 520,573 (Goal 97.4%, TRT 64.9%); tb_g985f3+polish 522,997 (Goal 97.4%, TRT 65.1%).

Full per-stage settings, seeds, standard errors, and calibration details are in the corresponding files under `experimental/das_tablebase/data/l18_nnb/logs/` (`mixed_g985f1_train`, `harvest_g985f1`, `dig_g985f1`, `polish_g985f1`, `stick_g985f1_polish_pre`, `solve_g985f3`, `bench_*_5k`, `bench_*2ply`, `stick_g985f3_post`).


### Second attempt at γ = 0.985 — analysis

**What worked:**

- **Calibrated γ=0.975 boundary as scaffolding.** gen975g (empty read 6.157, stick-audited at γ=0.975) under γ=0.985 produced a first anchor at E = 7.317 instead of attempt 1's 4.961, and a clean distill with normal health (valMAE 0.0462 vs 0.0644; Messy p95 +0.125 vs +0.177; standalone walker 403,598 vs 376,089). The depressed-but-close boundary removed the chaotic margin regime (single margin-0.0 scaffolding solve, no conditional re-solves).
- **PPI calibration (not policy).** gen985f reads undervalue its own policy on every core stick board (bias −0.765, maxpos −0.437 at H0–H12) — a safe-sign boundary despite a degraded standalone policy. Its grounded solve (tb_g985f1) landed within +0.455 Teq mean stick gap of its boundary policy's realized returns, vs +2.387 for the dig-path TB whose boundary reads stayed on the depressed tb_g985f0 scale. PPI's product here was again calibrated *values at the γ=0.985 scale* (empty read 8.415), which the non-PPI loop then preserved (polish empty read 8.848 vs TB E 8.847).
- **Both-paths comparison.** Running PPI-boundary and dig-boundary re-solves from the same anchor cleanly separated policy strength (dig net standalone 440,972 vs gen985f 325,920) from anchor scale quality (stick gaps +2.387 vs +0.455). Pairing scores tied; anchor quality did not.
- **Non-PPI loop convergence diagnostic.** Mixed distill → dig → polish → re-solve moved E 8.847 → 8.993 (+0.146) with 5,000g bench tied (adjusted ≈922k vs ≈918k) and stick gap closing slowly (+1.916 → +1.773): the iteration is flat at this boundary/states, mirroring the γ=0.975 r4/r5 plateau. The loop's remaining error is boundary-bound (exits priced by reads anchored to the tb_g985f1 scale), not iteration-bound.
- **Hygiene fixes held:** suite excluded from PPI labels (dig numbers honest: clean 73.3% → gen 75.2% → mixedclean 77.0% → dig 82.3% → polish 82.8%); every bench/dig output persisted to `logs/`; no copied values entered this doc.

**What didn't:**

- **PPI policy degradation persists at γ=0.985.** gen985f standalone fell 403,598 → 325,920 (−19%; attempt 1: −27%) with the same label valMAE (0.418 vs 0.42). Value-only fitting on M=48 playout labels still churns ordering; the healthier anchor reduced but did not eliminate it. PPI from strong walkers remains a values-only operator (Phase 7 conclusion stands).
- **Frontier-audit v2 under a depressed bootstrap TB is not interpretable absolutely.** gen985f audit B p95pos = +3.326 (read−label) largely measures the bootstrap TB's depression (hybrid labels terminate into tb_g985f0 values), contradicting the stick's full-episode sign test. Audit conclusions require a near-true bootstrap TB, as at γ=0.975.
- **Standalone policy ceiling.** Even after dig+polish at matched scale, the best standalone is 454,633/Goal 85.4% vs γ=0.975 finals ~493k/89–90% — the γ=0.985 nets are not obviously better policies; gains came from TB pairing/search (2-ply Goal 97.4%).
- **Goal headroom is approximation-limited, not risk-limited.** 1-ply Goal ~92.5% vs 2-ply 97.4% at identical TRT (~65%) shows most remaining deaths are exit-pricing/coverage losses on the ~12% allOut decisions, not deliberate Tetris gambles. Neither more loop iterations (flat) nor γ economics explain them.

**Interpretation of final results.** Two independent attempts — attempt 1 (chaotic: collapsed boundary, margins 0.0→0.80→0.15, conditional solves) and attempt 2 (clean start, calibrated boundary, staged gates, both-paths test, non-PPI loop) — converge to the same neighborhood: adjusted metric ≈918–926k (attempt 2 best confirmed: tb_g985f1+mixedpolish 505,636 @5,000g, Goal 92.48%, TRT 64.49%, adj ≈922k; 2-ply 522,997 @500g, Goal 97.4%), vs attempt 1's ≈922k (497,137 @2,000g, Goal 94.4%, TRT 62.5%). Training chaos cost interpretability and efficiency in attempt 1, but the endpoint is robust — which points at γ=0.985 economics (TRT ~62–65%, burn cost falling, score₁₃₀ ~26k below the γ=0.975 champion at matched Goal) rather than pipeline instability as the binding constraint. γ=0.985 is therefore dominated by γ=0.975 (adj ≈953k) on current evidence and is **closed**; remaining improvement levers (coverage, state selection, dig-teacher scale, margin tests) are better spent at γ=0.975, where the adjusted optimum sits and the ecosystem (gen975g boundary, tb_g975r5 anchor) is mature. Attempt-2 artifacts (tb_g985f0/f1/f2/f3, gen985f, dig985f0, mixedclean/dig/polish nets) are retained for comparison and as potential scaffolding, not as candidates.

## Phase 7 — PPI investigation: bootstrapping weak walkers vs refining strong ones


Pass 2's failure was investigated as its own experiment series: every PPI variant trained *from* final975 (standalone 493,039, Goal 89.0%) degraded its policy, while the same recipe from weak walkers (clean0 → gen1, clean_g975r0 → gen975) had worked. Results (standalone 2,000g; stick bias = core reads − own-policy oracle, 17 boards):

| Student | Recipe | Standalone | Stick bias |
|---|---|---:|---:|
| gen975b | h=80 value-only, lr1e-3 × 100ep | 357,578 | +0.56 |
| gen975c | h=80 + rank4, lr1e-3 × 100ep | 322,055 | +0.78 |
| sweepA/B | h=80 value-only, 20ep, lr3e-4 / lr1e-3 | 364,656 / 321,710 | — |
| sweepC/D | h=80 + rank1.5/rank4, 20ep | 411,583 / 397,324 | — |
| gen975d | h=8 + rank4, lr1e-3 × 150ep | 398,796 | −0.49 |
| gen975d2 | h=8 + rank4, lr3e-4 × 20ep (proximal) | **494,489** | −1.29 |
| gen975e | mixed-anchor (TB 85% + h=8 labels 15%), lr3e-4 × 20ep | 452,017 | −0.93 |
| gen975f | proximal gen-2 (labels under gen975d2), lr3e-4 × 20ep | 465,872 | −1.11 |
| gen975g | h=80 labels + rank-source=net imitation contrasts (rw=4, 100ep) | 448,913 | −0.171 |

Mechanism, in one decomposition: **Δ(student − walker) ≈ level gain − ordering loss**, where level gain scales with the walker's miscalibration and ordering loss (regression noise flipping sibling argmaxes whose true gaps are ~0.1–0.5 Teq) is roughly walker-independent. Weak walkers (level error 0.5–1.3 Teq) gain net-positive; dig-refined final975 (levels already consistent) only pays the ordering loss. But there is a second, structural reason a strong walker cannot stay put under PPI: **the two operators have different fixed points.** PPI's operator maps V → V^π_V (value of the greedy policy w.r.t. V); its fixed point is a self-consistent greedy policy. The TB solve's operator is Bellman optimality against a boundary; final975 sits near *that* fixed point (plus dig refinements), not PPI's. A PPI step from final975 therefore moves toward a different fixed point — the best self-consistent standalone-net policy — which is worse than the hybrid TB+NN policy final975 was distilled from. "Near-optimal should stay stationary" holds only within one operator. Contributing factors measured along the way:

- **Distribution shift:** stratified label pools oversample tall/holed boards 10–50× vs on-policy frequency; every failed student plays taller (avgMaxH 8.6–9.3 vs final975's 7.75) — fringe fitting leaks into mainline height preferences.
- **Bootstrap anchoring is output-space, not parameter-space:** at h=8 labels are ~93% walker reads, yet 150 epochs on 5.6k boards still moved stick reads by ±0.5–0.8 (memorization + interference). Proximal stepping (gen975d2) preserves policy but leaves values lagging realized returns by −1.29; a second proximal generation (gen975f) erodes policy again (−28k) while bias barely shrinks (−1.11) — the exchange rate is unfavorable from a strong start.
- **Rank loss needs anchored levels:** at rw=4 with valWeight=1.0 (label-only defaults) levels float (+0.78 bias, gen975c); the playout plan's successful gen-1_rank paired rank4 with h=4 anchored targets and a 200k-board value corpus. Checkpoint selection by label valMAE does not protect ordering either — valMAE improves while policy rots.
- **Sign diagnostic:** student stick bias ≈ V^walker − V^student realized gap. Negative from weak walkers (student better than walker), positive from strong (student worse). The stick therefore predicts PPI-step viability before training: if the walker already realizes its reads, skip the step *as policy generation*; it may still be worth it as boundary calibration if frontier reads are miscalibrated (check bias/max-positive-error per stratum, not just the mean).

Practical consequence, refined: PPI's reliable product in this system is **calibrated values for downstream exact operators**, not a better standalone policy. From weak walkers both effects coincide (pass-1 gen nets at all three γs). From strong walkers the policy still degrades, but the values can still be the best boundary available: gen975g (imitation-trained, stick bias −0.171, maxpos −0.006 — the most calibrated boundary reads measured) as tb_g975r3's boundary lifted E by +0.46 to 6.433 despite its own standalone policy being 44k below final975's, and gen1's grounded levels unlocked tb1g/tb2g at γ=0.955/0.975 despite its standalone policy merely matching clean0's. Judge a PPI student by the downstream operator it feeds (solve lift, distill dig recovery), not by standalone score alone. Refinement of the *policy itself* from a dig-trained walker should use exact Bellman machinery (TB re-solves + dig teacher), both already in the loop. Untested variants that could change the policy side: policy imitation at larger scale (gen975g was the first test — calibration fixed, policy still −44k), high-M′ (≥500) CRN rank contrasts on few boards, and checkpoint selection by standalone bench rather than label valMAE.

### Frontier alignment audit — specification (v2 as-built, validated on known checkpoints)

**Purpose.** Answer one question for a candidate boundary net N at planned margin m: *can N be safely used as the solver boundary for the next solve, and at what margin?* “Safely” splits into two separately measurable claims:

- **Stability:** reads on the solver-exit distribution do not overpay realized continuations beyond m (positive tail ≤ m). Underestimating boundaries (including V(exit)=0) are always stable — their fixed points sit below V\* — but may be arbitrarily inaccurate.
- **Accuracy:** signed bias on that distribution is small vs the burn cost (c ≈ 0.12 Teq/line), so the resulting TB fixed point is not materially depressed or inflated. A boundary can be stable-but-inaccurate (scaffolding: legitimate only when a grounding step follows, never benchmarked as-is) or accurate-but-unstable (inflated tail: cash-out/spire risk). Production boundaries need both.

**Board set (fixed, 2,100 boards, stick excluded).** Three strata: **A — clean in-TB** (700 boards from the core state set, 0 holes, height ≤ 11, verified in-TB at generation time; measures distill fidelity + anchor depression), **B — one-step-out frontier** (700 OUT children of in-TB boards, max 3 per parent; the distribution the solver margin actually faces), **C — deep frontier** (700 dig-harvest crisis boards; calibration tail where distills/PPI labels do their work). v1 (2,062 pooled boards, own-policy only) is superseded: its blended bias conflated A-depression with B-calibration.

**Oracle and termination.** Two policies, same boards/episodes structure (M=128 plays/board, paired deal streams across candidates):

- *Hybrid policy (primary for accuracy):* play exactly as the runtime agent does — exact TB values for in-TB children, candidate-net reads elsewhere (1-ply, margin 0.05). Comparable across candidates only against the same TB, and unavailable pre-solve (no paired TB yet; the predecessor TB is often depressed, which would contaminate labels).
- *Own policy (candidate alone, no TB):* the conservative stability bound — if reads never exceed own-policy realized returns by more than the margin, they cannot overpay against optimal continuations (V\* ≥ V^π pointwise). TB-independent, so it is the pre-solve margin-sizing and cross-generation measure.

Episodes terminate early: minimum 80 pieces for the audit (~32 lines; TB bootstrap makes echo weight largely irrelevant where termination boards are in-TB), then stop at topout or at a high-quality board (TB value ≥ 0.85·E[V(0)] if in-TB, else candidate read ≥ 0.85·empty-board read), bootstrapping with the TB value where available and the candidate read otherwise. (For PPI *training* labels the same rule should use minH=120, where candidate-read echo weight falls to 0.30 at γ=0.975.)

**Metrics (per stratum, π-mean reads).** Strata: **A** = clean boards inside the TB; **B** = boards one step outside it (children of in-TB boards the solver might exit to); **C** = deep-frontier crisis boards (dig-harvest style, several misses from the TB).

- **Fidelity:** *read − TB* on A — is the net faithful to its teacher TB where the TB exists?
- **Anchor depression:** *TB − label* on A — does realized play beat the TB's own claims (TB depressed)?
- **Boundary error:** *read − label* on B and C separately — report bias, MAE, and p95 of positive error (the stability tail), plus TB-termination fraction as a contamination diagnostic (below ~0.5, labels partly echo candidate reads and bias is understated).

**Gates.**
- *Margin sizing:* m = clamp(ceil(p95pos on B to 0.05), 0.15, 0.80). (v1 evidence: gen975g grounded cleanly at m=0.15 despite deep-frontier p95pos +1.25 on tall dig boards — sizing from deep boards over-depresses; B is the margin-relevant distribution. The ceil-to-0.05 with floor 0.15 is provisional until B-stratum data accumulates.)
- *Boundary-ready:* fidelity |bias| ≤ 0.15 on A **and** p95pos_B ≤ max(m, 0.5) **and** |bias_B| ≤ 0.8 (accuracy gate is looser than stability: a uniformly depressed-but-faithful net is stable scaffolding, an inflated-tail net is not).
- *Anchor gate:* depression ≥ 0.6 on A (vs hybrid oracle) means ground the TB first (PPI + re-solve) before dig training on it.
- *Pre-PPI decision:* audit the walker net first; PPI is indicated iff |bias| > 0.2 on B/C or anchor depression > 0.2 on A. If the walker already passes, skip PPI — from a calibrated walker it can only erode ordering.
- *Post-PPI verification:* same boards, require bias and p95pos_B to shrink before boundary use; a student whose bias grows or flips sign (gen975b pattern) is rejected regardless of label valMAE.

**Validation (v2 audit on known checkpoints, hybrid oracle, M=128, minH=80):**

| Net (paired TB) | Fidelity A | Anchor depr. A | Boundary bias B | p95pos B | Verdict vs known outcome |
|---|---:|---:|---:|---:|---|
| final975 (tb_g975r1) | +0.078 | −1.107 | −1.682 | −0.624 | Faithful distill of depressed TB — correctly flagged anchor-depressed, stable |
| gen975b (tb_g975r2) | +0.487 | +1.275 | +1.267 | +1.941 | Correctly rejected (p95pos > any m ≤ 0.80) — matches downstream collapse |
| gen975g (tb_g975r3) | +0.023 | −0.533 | −0.742 | +0.348 | Passes: margin rule → 0.35 (used 0.15 successfully; rule conservative by ~0.2, acceptable) |

**Cost:** ~3–5 min per net at M=128/minH=80 (v2 measured ~3 min/net). Implementation: exit-set generator + hybrid mode in the audit tool (scratch tools, not committed); selection from existing stratify stats.


## Phase 8 — State-set census, selection, and scaling (Dec 12)

**Census.** Rollout visit counts under the champion policy (tb_g975r5+final975d, ε=0.08): two independent 100k-game halves plus a 2M-game massive census (20×100k chunks, each persisted; counts merged exactly for TB boards, bucket-merged for all boards — 206M unique boards in 2M games; ≥2 visits: 27.3M, ≥3: 14.5M, ≥5: 7.45M). Split-half reliability (100k scale): ≥2 visits Jaccard 0.372 / overlap 54.2%, ≥3: 0.491/65.9%, ≥5: 0.587/74.0%, ≥10: 0.674/80.6% — the ≥2 admission rule is ~46% sampling noise at generation scale. Against the combined census, r5core captures 99.79% of ≥10-visit boards and 95.65% of ≥4-visit boards, but 37.9% of its slots are never visited in 200k games (newly admitted boards: 61.9% dead, 14.4% replicate ≥2). At 2M scale most of the tail resolves as real-but-rare: dead slots fall to 5.4%, new-admission ≥2 replication rises to 75.3%, and 1M-scale split-half overlap reaches 90.4% (visit correlation 0.9994).

**Selection slate at 5M** (all solves: boundary gen975g @ margin 0.05, init tb_g975r5, γ=0.975; bench with final975d). Overlap with incumbent r5core in parentheses.

| State set | E[V(0)] | 5,000g score | Goal | Hit | Adjusted |
|---|---:|---:|---:|---:|---:|
| Incumbent (visits≥2 generation) | 6.519 | 532,435 | 93.5% | ~85.5% | ≈953k |
| pop5 — strict popularity, ≥7/2M games (64%) | 6.549 | 530,509 | 92.76% | 87.4% | ≈948k |
| strat5 — stratified by visit-mass quotas (58%) | 6.532 | 531,795 | 93.34% | 86.7% | ≈952k |
| nnerr5 — nn-error score, ≥3 pool, protected top-500k visits (43%) | 6.516 | 530,888 | 93.24% | 85.8% | ≈950k |

All tied within noise. Popularity buys hit rate (+1.9pp) without converting to score.

**Margin tests.** Runtime out-margin sweep on the champion pairing (2,000g): m=0.0: 531,057/92.35%, m=0.05: 531,585/93.20%, m=0.1: 530,517/93.55%, m=0.2: 522,810/91.55%, m=0.3: 520,721/91.20% — flat on [0, 0.1], degrading above. Solver margin probe to m=0.0 (tb_g975r6, boundary gen975g): E = 6.558, steps 39.8, z = 0.60 PASS, bench 530,806/93.40% @5,000g — tied with the incumbent; the margin lever is exhausted at this boundary.

**Size scaling (strict popularity from the merged census).**

| TB | Boards | E[V(0)] | Solve | 5,000g (1-ply) | Hit | 2-ply (500g) |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent r5 | 5M | 6.519 | — | 532,435 / 93.5% | ~85.5% | 551,613 / 97.2% |
| pop10 (≥4 visits) | 9.85M | 6.613 | 1,208s | 531,839 / 93.04% | 90.1% | 547,809 / 95.8% |
| pop15 (≥3 visits) | 14.51M | 6.652 | 1,752s | 531,270 / 92.52% | 91.4% | 550,280 / 97.6% |

Hit rate and E rise monotonically with size; bench score/Goal are flat at both 1-ply and 2-ply (all within ~1 SE of the incumbent). **Interpretation:** at γ=0.975 with a calibrated boundary, neither selection criteria nor size (5M→15M) is the binding constraint — exit pricing on the residual allOut boards is (2-ply still buys +3.7pp Goal at identical TRT). The remaining candidate levers are dig-teacher scale-up and a higher-γ probe, neither yet run. (Death-penalty reward shaping was considered and dropped as largely redundant with raising γ: V_C(s) = V₀(s) − C·E[γ^τ] is, up to a constant shift, a discounted-survival bonus, the same first-order incentive as raising γ; the only distinct limit is pure survival with zero Tetrises, which neither objective seeks.) Logs: `census_halfA/B`, `census_massive_part00–19`, `census_merge/select.log`, `census_massive_analysis.txt`, `solve_g975pop5/strat5/nnerr5/pop10/pop15.log`, `bench_g975*_final975d_*.log`.

**50,000-game confirmation (1-ply, seed 30,000,000 schedule, final975d):** incumbent 5M: 532,610 ± 435, Goal 93.16%, Hit 85.47% (adj ≈951.8k); pop10: 533,456 ± 436, Goal 93.16%, Hit 90.27% (adj ≈952.7k); pop15: 534,071 ± 436, Goal 93.07%, Hit 91.47% (adj ≈952.9k). Score increases monotonically with size (+846 per step, +1,461 total; unpaired SE of the 15M−5M difference ≈616), while Goal is unchanged (93.16/93.16/93.07%) and TRT rises slightly (68.69% → 68.98%). The differences are an order of magnitude below the 1→2-ply gap; coverage beyond 5M buys ~+0.3% score, not survival.

## Phase 9 — Dig-frac, teacher scale, and architecture probes (Dec 13, autonomous queue)

**Frac probes (warm from final975d, teacherB 12k decisions, 192×64, pairing = tb_g975r5+net):** frac 0.15 (dig2): standalone 524,486, dig 93.65%, pairing 532,368@2,000g. Frac 0.50 (bigfrac, seed 74000013): 519,860, dig 94.15%, pairing 535,281@5,000g (Goal 93.66%). Frac 0.50 replicate (bigfracB, seed 74000014): 517,027, dig 93.95%, pairing 536,498@2,000g and **535,986 ± 416 @50,000g, Goal 93.73%** (adjusted ≈957.8k vs incumbent final975d 532,610 ± 435, Goal 93.16%, adj ≈951.8k at 50,000g — +3,376 score, +0.57pp Goal). Frac 0.85: 514,391, dig 94.35%, pairing 534,657@2,000g. Boundary-read deltas vs final975d on the ≥3-visit pool (10.35M out-of-TB boards): bigfracB mean Δ +0.0106, mean |Δ| 0.0346, p95 |Δ| 0.0943; frac85 mean |Δ| 0.0412 — the frac-trained nets differ from final975d by <0.05 Teq almost everywhere, yet pairing gains ~+3–6k adjusted; the improvement is concentrated in decision-relevant OOB boards, and a boundary re-solve was correctly skipped (expected lift ≪0.05 E).

**Teacher scale.** Three additional 12k harvests (seeds 74000112–14) merged with teacherB into teacherBig (48,000 decisions, 1,040,516 moves) via grouped-layout SRDIGT02 concatenation with cumulative moveOffset adjustment, validated against the loader's contiguity/size checks and consumed successfully by the trainer.

**Architecture probes — inconclusive, no weight placed:** two cold 256×64 runs (frac 0.5 on teacherBig; 600k decisions: standalone 516,288, dig 94.80%, pairing 536,258@2,000g; 2.4M decisions: standalone 513,406, dig 94.60%, pairing 532,467@2,000g / 533,988@50,000g) are **not interpretable** as capacity evidence: both were still improving at the 35-epoch cutoff without reaching the warm 192×64 net's fidelity, and the "scaled data" axis scaled in-TB distill decisions (runtime-irrelevant, TB lookup overrides) while OOB teacher data stayed fixed at 48k decisions. They neither support nor refute a capacity effect and should be disregarded for that question. (A continuation of the 600k run for +35 epochs at lr 7e-4 reached valMAE 0.0363/top1 88.71% with pairing tied at 536,347@2,000g — the curve flattening, still short of the warm 192 net's 0.0324/89.09% fidelity; on this data mixture capacity-at-convergence is effectively answered in the negative (extra 35 epochs plateaued at the same bench level, still short of warm-192 fidelity); only capacity × OOB-data scale (≫48k unique teacher decisions) remains untested.) The open explanations for the persistent 1→2-ply gap (+15–35k, during which ply-2 uses no information unavailable to the 1-ply policy) remain: feature representation (fv3 summaries vs exact board), training objective/distribution (value regression dominated by in-TB boards the runtime never queries the net on, the out-of-TB teacher already labels T1/T2/T3 decisions with 2-ply/3-ply Bellman expectimax, just at 12–48k-decision scale under tier quotas and diluted by in-TB-majority value loss), and OOB-data scale. The frac=0.5 and frac=0.85 192×64 nets are tied at 50,000g (bigfrac 535,677/93.59%, bigfracB 535,986/93.73%, frac85 535,682/93.88%; adj ≈957–958k vs incumbent ≈951.8k, +3.1–3.4k score each) — a small, replicated gain with flat dose-response above frac 0.5. Next candidates if pursued: teacher-data scale-up with the existing search-labelled teacher, capacity at convergence with OOB-scaled data, and feature representation (fv3 vs exact board). Logs: `queue_driver.log`, `frac85/bigfracB/big256/big256data_g975r5.log`, `harvest_g975r5B2–B4.log`, `bench/digeval_g975r5*.log`, `pool3_err_bigfracB/frac85.bin`.

## Appendix: all full-game benchmarks

Every `benchmark_20row` run from this pilot, in execution order (condensed: margin sweeps and A/B pairs share a row; bold rows are the load-bearing comparisons). Unless noted: paired games, seed 30,000,000, L18 130-line cap, NES RNG, runtime margin 0.05, 1-ply hybrid. Standalone rows omit the TB (NN-only agent).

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
| 19 | tb4g + control clean | 2,000, 1-ply, m0.05 | 467,897 ± 3,600 | 74.3% | 66.4% | 82.0% |
| 20 | tb4g + mixedclean | 2,000, 1-ply, m0.05 | 495,097 ± 3,066 | 82.9% | 66.9% | 82.6% |
| **21** | **tb4g + nn6 (mixedpolish)** | **2,000 + 5,000, 1-ply, m0.05** | **503,415 / 499,408** | **86.9% / 86.6%** | **66.1% / 66.0%** | **81.6% / 81.4%** |
| **22** | **tb4g + nn6** | **500, 2-ply allOut, m0.05** | **527,988 ± 4,194** | **93.8%** | **67.1%** | **82.2%** |
| **23** | **tb_g975r1 + final975** | **2,000 + 5,000, 1-ply, m0.05** | **507,211 / 509,484** | **89.8% / 90.5%** | **66.5% / 66.4%** | **86.9%** |
| 24 | tb_g975r1 + mixedclean_g975 | 2,000, 1-ply, m0.05 | 479,264 ± 3,308 | 80.0% | 66.6% | 86.6% |
| 25 | tb_g975r1 + control_g975 | 2,000, 1-ply, m0.05 | 481,315 ± 3,175 | 80.4% | 66.1% | 86.4% |
| 26 | tb_g975r2 + mixedp2 (failed lineage) | 2,000, 1-ply, m0.05 | 259,891 ± 3,322 | 48.3% | 38.4% | 40.7% |
| **27** | **tb_g965r1 + final965** | **2,000 + 5,000, 1-ply, m0.05** | **516,502 / 514,098** | **89.2% / 88.2%** | **67.9% / 67.9%** | **82.8%** |
| 28 | tb_g965r1 + mixedclean_g965 | 2,000, 1-ply, m0.05 | 453,090 ± 3,773 | 68.8% | 67.0% | 78.6% |
| 29 | tb_g965r1 + control_g965 | 2,000, 1-ply, m0.05 | 472,509 ± 3,659 | 74.4% | 68.0% | 83.9% |
| **30** | **tb_g965r1 + final965** | **500, 2-ply allOut, m0.05** | **549,351 ± 3,395** | **96.6%** | **70.0%** | **85.7%** |
| 31 | tb_g965 (α lineage, superseded) + gen965 | 2,000, 1-ply, m0.05/m0.15 | 283,518 / 376,297 | 44.4% / 57.8% | 47.9% / 59.8% | 31.5% / 56.8% |
| 32 | PPI-from-final975 students standalone (gen975b / gen975c / sweepA–D / gen975d / gen975d2 / gen975e / gen975f / gen975g) | 2,000, NN-only | 357,578 / 322,055 / 322–412k / 398,796 / 494,489 / 452,017 / 465,872 / 448,913 | 59.9% / 55.0% / 46–75% / 64.7% / 87.6% / 77.7% / 78.0% / 77.1% | — | — |
| 33 | tb_g975r3 + mixedclean_r3 | 2,000, 1-ply, m0.05 | 517,514 ± 2,585 | 88.9% | 68.2% | 84.0% |
| **34** | **tb_g975r3 + final975b** | **2,000 + 5,000, 1-ply, m0.05** | **532,348 / 529,936** | **92.4% / 92.5%** | **68.9% / 68.5%** | **85.1% / 84.8%** |
| **35** | **tb_g975r3 + final975b** | **500, 2-ply allOut, m0.05** | **546,990 ± 3,794** | **95.6%** | **70.1%** | **86.2%** |
| 36 | tb_g975r4 + mixedclean_r4 | 2,000, 1-ply, m0.05 | 519,405 ± 2,526 | 89.6% | 68.2% | 84.7% |
| **37** | **tb_g975r4 + final975c** | **2,000 + 5,000, 1-ply, m0.05** | **531,033 / 528,517** | **93.0% / 92.6%** | **68.6% / 68.3%** | **85.6% / 85.3%** |
| **38** | **tb_g975r4 + final975c** | **500, 2-ply allOut, m0.05** | **546,103 ± 3,621** | **95.6%** | **69.6%** | **86.7%** |
| 39 | tb_g975r5 + final975b (pairing check) | 2,000, 1-ply, m0.05 | 533,153 ± 2,143 | 93.7% | 68.7% | 86.0% |
| 40 | tb_g975r5 + mixedclean_r5 | 2,000, 1-ply, m0.05 | 519,589 ± 2,549 | 89.1% | 68.3% | 84.6% |
| **41** | **tb_g975r5 + final975d** | **2,000 + 5,000, 1-ply, m0.05** | **531,585 / 532,435** | **93.2% / 93.5%** | **68.8% / 68.6%** | **85.6% / 85.3%** |
| **42** | **tb_g975r5 + final975d** | **500, 2-ply allOut, m0.05** | **551,613 ± 3,105** | **97.2%** | **69.9%** | **86.7%** |
| 43 | gen985 / gen985b-prox standalone | 2,000, NN-only | 272,898 / 324,442 | 42.1% / 57.4% | 47.1% / 48.5% | — |
| 44 | tb_g985r2 + mixedclean_985r2 | 2,000, 1-ply, m0.05 | 471,566 ± 2,768 | 84.8% | 62.3% | 89.0% |
| 45 | tb_g985r2 + final985b | 2,000, 1-ply, m0.05 | 497,137 ± 1,911 | 94.4% | 62.5% | 89.6% |

Rows 9, 11, and 12 are the level-mismatch margin sweeps: gen1's grounded levels sit ~0.5 above tb0 (shrinking to ~0.2 above tb2g), so each pairing has an optimal compensating runtime margin; the scale-matched pairings play best at the standard 0.05. Row 32 collects the failed PPI-refinement students (see Phase 6 subsection); final975 standalone reference is 493,039 (2,000g, Goal 89.0%).

## Conclusions

1. **A warped anchor cannot be healed by looping through it.** When the TB uniformly undervalues boards (measured here by oracle−TB ≈ +0.5), every Bellman-teacher round re-encodes the warp — on crisis strata it amplifies it (3hole error compounded 0.71 → 1.96 over two rounds). The cliff Δ pinned at ≈ −1.3 burn-units regardless of rounds or rank weight.
2. **Digging works iff the anchor is grounded.** Same recipe, same states: −22k/−11.7pp from tb0, +31k/+4.6pp from tb2g. Check anchor quality with the frontier alignment audit *before* dig training (specification in Phase 7); a uniform oracle−TB gap anywhere near 0.5 Teq means stop and ground first.
3. **Playout labels break the echo.** One PPI generation (h=80, warm, value-only) produced a net whose levels match realized returns (bias ≈ 0 vs −0.47) and whose dig recovery jumped 20pp, at ~15 min of labeling. The remaining bias after grounding is margin-shaped: solver margin should be sized from stick-calibrated error (~0.1 → m≈0.3), not label valMAE.
4. **Rank weight on echo targets is a dead knob** (measured nil effect, rw 1.5→4.0). Rank targets must come from realized sibling returns to matter — consistent with the playout plan's control experiment (echo-rank 31.2% vs reality-rank 50.0% recovery).
5. **The salvageable loop (audit-gated at every boundary change):** biased/cheap TB → frontier audit (is PPI needed? size the margin) → playout gen-1 (grounded levels, clean ordering — PPI as bootstrap only) → frontier audit (verify calibration, reject sign-flips) → re-solve TB with gen-1 boundary at audit-sized margin → mixed clean distill (TB decisions + fixed fringe subset at prior-gen reads) → frontier audit (anchor gate before dig) → U2 dig curriculum on the grounded TB. Subsequent refinement uses TB re-solves + dig stages, not further PPI generations from strong walkers (see conclusion 8), with the audit re-run before each new boundary net is trusted. Total wall time here was ~1 h50 m including diagnostics for Phases 1–3; the Phase 5 mixed iteration adds ~1 h.
6. **Fringe diversity belongs in training data, not TB slots.** An 800k stratified reserve pinned inside the TB bought ~+3.5k runtime and +1.7pp hit (Phase 4) at the cost of 16% of core slots, because disconnected fringe values are boundary-priced anyway. The same fixed 150k subset as a distillation supplement (prior-gen plain π-reads at ~15% weight) instead bought +27k runtime and +7.7pp dig recovery at the clean stage alone (Phase 5) — persistence is a training-data property, and it works. Caveat from Phase 6: at γ=0.965 the same recipe *hurt* (−19k vs control) when the fringe labeler (gen965b) overvalued fringe boards — fringe labels inherit the labeler net's bias sign.
7. **γ is a real lever, and fresh unscaled lineages beat α-bridges.** Both unscaled-boundary candidates beat the 0.955 incumbent at pass-1 depth (0.965: 514,098, Goal 88.2%; 0.975: 509,484, Goal 90.5%; incumbent: 499,408, Goal 86.6%), and the 0.975 pass-2 recovery (imitation-net boundary on the sound tb_g975r2, then mixed distill + dig) reached **529,936 @5,000g, Goal 92.5%** — leading both metrics, albeit at pass-2 depth vs 0.965's pass-1. A further refresh+resolve iteration at γ=0.975 then tied within noise (528,517, Goal 92.6%): at 5M with this boundary/margin the pipeline is converged, so remaining gains must come from coverage (15M), margin, or γ extension — not more rounds. The α-bootstrap candidate at 0.965 failed at the policy level (standalone 362,588; TB claims exceeded realized returns by ~1.8 Teq at empty) — value-only training through a scale shift damages ordering. And a PPI student that *overvalues* its own policy (+0.56 stick bias) poisons downstream distills even when its TB solve survives at a covering margin: check bias sign on the stick before every grounded re-solve. A further margin probe (0.15 → 0.05) plus state-refresh iteration at γ=0.975 tied within noise (532,435, Goal 93.5%; adjusted ≈953k) — the 5M pipeline is converged at this boundary/margin, so remaining gains must come from coverage (15M), γ extension, or margin/coverage interaction, not more rounds. Note TRT is γ-invariant in Teq terms (burn cost (1−γ)E − 1/30 ≈ 0.12–0.13 at γ=0.955–0.975 because E scales ~1/(1−γ⁴)); higher γ buys Goal% (survival tail), not Tetris rate — until γ=0.985, where realized E grows slower than theoretical, burn cost falls to 0.081, TRT drops to 62.5%, and the adjusted metric (≈922k) falls below γ=0.975 (≈953k) despite the highest Goal% (94.4%).
8. **PPI is a value-grounding operator, not a policy-refinement operator.** Its fixed point (self-consistent greedy policy) differs from the TB Bellman-optimal fixed point, so a step from a dig-refined walker moves toward a different optimum — seven configurations from final975 all degraded standalone policy (322–494k vs 493k) via ordering drift from noisy regression on small stratified label sets, while the same recipes from weak walkers gained (level correction ≫ ordering loss; student stick bias sign predicts the regime). But the step's *product* — calibrated values — still pays downstream even when the student policy is worse: gen975g (standalone 448,913) as boundary lifted tb_g975r3 to E = 6.433, and gen1's grounded levels unlocked tb1g/tb2g despite its policy merely matching clean0's. Judge PPI students by the downstream operator they feed (solve lift, distill dig recovery), not by standalone score alone; refine policies with exact Bellman machinery (TB re-solves + dig teacher).
9. **Gate every boundary change with the frontier alignment audit.** The audit (Phase 7 specification: fixed A/B/C-stratified board set, hybrid primary oracle with own-policy conservative bound, minH=80 audit episodes / minH=120 training labels, M=128) answers the only question that matters before a solve: is this net's exit pricing stable (B-stratum positive tail ≤ planned margin) and accurate (bias small vs burn cost)? It retrospectively separates every failure mode in this pilot (faithful distill of depressed TB vs inflated net vs lagging values) at ~3 min per net — cheap insurance against 12-minute solves built on un-audited boundaries. Recommended standing practice: audit before PPI (necessity), audit to size the margin, audit after PPI (verification), audit before dig (anchor gate). Nets that fail the gate are rejected as boundaries regardless of label valMAE or standalone score.


10. **State selection and size are not binding constraints at γ=0.975.** A 2M-game census shows the popular-board head is already saturated at 5M (≥10-visit capture 99.79%), while ≥2-visit generation admission is ~46% noise that mostly resolves into real-but-rare boards at scale (dead slots 37.9% at 200k games → 5.4% at 2M). Strict popularity, visit-mass stratification, and nn-error selection at 5M all tie the incumbent within noise despite only 43–64% set overlap, and 10M/15M popularity solves raise hit rate (85.5% → 90.1% → 91.4%) and E without moving bench score/Goal at 1-ply or 2-ply. Runtime/solver margin probes are likewise flat (runtime [0, 0.1]; solver m=0 tied). The residual gap is exit-pricing quality on allOut decisions (2-ply buys +3.7pp Goal at identical TRT), pointing at dig-teacher scale rather than more coverage.

## Artifacts

- Solver flag `--boundary-allow-cross-level` (NNB-only, loud warning) in `experimental/das_tablebase/solve_20row.cpp`; L18 parametrization of `nnb_oracle_prober.cpp` and `nnb_playout_labeler.cpp`; level derivation + mixed TB-distill mode in `nnb_label_trainer.cpp`.
- Runbook: `experimental/das_tablebase/run_dec10_l19bound_nnb_l18_pilot.sh`.
- All TBs/nets/teachers/labels/logs under `experimental/das_tablebase/data/l18_nnb/dec10_*`; stick logs in `logs/stick_*.log`; linear fit, feature dump, stratify, read-dump, and subset-selection scripts were run from scratch space (not committed).

## Open follow-ups (not done here)

- PPI from a strong walker via high-M′ (≥500) CRN rank contrasts with policy-metric checkpointing, or policy imitation at larger scale — the untested variants from Phase 7 (imitation at 5.6k boards fixed calibration, bias −0.171, but standalone policy still fell 493k → 449k; plain value/rank regression at h=8/h=80 is measured-negative from dig-trained walkers).
- Fringe-frac sweep for mixed distillation (0.15 tested at three γs; try 0.30 and a rotating-supplement variant), plus a control dig stage for full attribution of the Phase 5 dig gain.
- γ decision between 0.965 (score-optimal at pass 1) and 0.975 (Goal-optimal; pass-2 recovery now leads both metrics at unequal depth; lower-margin probe done, plateau confirmed at 5M) needs a matched-depth 0.965 pass 2 and/or a 0.98 fresh lineage (γ=0.985 pass 1 done and rejected on adjusted metric ≈922k < 953k despite Goal 94.4%; 15M deferred until γ settles), with every boundary change frontier-audit-gated per the Phase 7 specification. Phase 8 tested 10M/15M popularity solves: hit rate rose to 90–91% but bench was flat, so coverage is no longer the open lever at γ=0.975; dig-teacher scale-up (existing search-labelled teacher at larger scale), capacity-at-convergence, and feature-representation tests are the untested candidates.
