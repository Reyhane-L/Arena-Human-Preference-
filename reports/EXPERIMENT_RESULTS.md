# Experiment Results — Phase 1 & 2 (E0–E9)

**Date:** 2026-11-30.
**Data:** `arena_features_slim.parquet`, produced by the user's script. It reproduces the notebook's split exactly: train 64,802 / val 13,838 / test 13,935, with identical per-class counts, 261 features and the same `TOP_LANGUAGES`. `test_features.csv` has 26,132 rows.
**Compute:** 2 CPU cores, 7 GB RAM. LightGBM 4.7.0, scikit-learn 1.9.1, PyTorch 2.15 (CPU).

**Protocol (as agreed)**
- All selection and tuning used **grouped 5-fold `StratifiedGroupKFold` inside TRAIN**, grouped by prompt with SEED = 42. This produces out-of-fold (OOF) predictions for all 64,802 training rows.
- Decision-layer parameters always come from OOF predictions. They are nested: tuned on 4 folds and applied to the 5th.
- **Validation was used twice.** Both uses are declared in §11; the second was needed because the first exposed a confound.
- **The notebook test split and the leaderboard were not touched.** No class proportions were estimated for the competition file, and no prior-shift correction was applied.
- Every prediction is swap-symmetrized by test-time averaging over A/B order. Every comparison is a paired bootstrap over prompt groups (B = 300 on OOF, 1,000 on validation), reported as `point [95% CI]`.
- Pre-registered adoption bar (from the research plan): CI excludes 0 **and** Δ log loss ≤ −0.002, or Δ minority AP ≥ +0.005, or Δ macro-F1 ≥ +0.005.

---

## 0. Summary of findings

1. **The competition file is a shifted population (E9).** An adversarial classifier separates it from training data with AUC 0.988. `user_tokens` is about 3.7× the first prompt's tokens at the median, vs about 1.0× in training. This is consistent with longer or multi-turn conversations (a hypothesis; there is no turns column to verify it). Every feature block is shifted. The notebook's own test split is not affected.
2. **More data still helps, mainly for both_bad (E1).** Each doubling of training data adds 0.010 / 0.008 / 0.006 macro-AUC. Going from 50% to 100% raises both_bad AUC by +0.011 [+0.008, +0.015] but tie AP only by +0.002 [−0.001, +0.006]. **The planned refit on train + val is justified.**
3. **Tie is still not recognized beyond its base rate.** Even with the best model and the best decision rule, tie-F1 sits at the "always predict tie" level: OOF 0.252 vs a trivial 0.265; validation 0.249 vs 0.258. both_bad clears its trivial level by +0.01 to +0.03. **A small high-precision region does exist:** among the 1% of rows most likely to be tie, 38.6% are ties (2.5× the base rate). For both_bad the figure is 34.7% (3.0×).
4. **The only real ranking gain came from booster regularization plus using all training rows (E2/E2b).** Against the notebook's plain booster, in OOF: log loss −0.0030 [−0.0040, −0.0019], macro-AUC +0.0037 [+0.0022, +0.0050], nested macro-F1 +0.0034 [+0.0005, +0.0063]. Minority AP changes are not significant. On validation the direction replicates but is not significant: macro-AUC +0.0019 [−0.0009, +0.0044]. The effect is smaller than validation can resolve.
5. **Clean negative results**, each adding to the notebook's existing nulls:
   - pair-distance / similarity / both-failure features (E3)
   - specialist tie and both_bad heads with fair capacity control (E4)
   - a structured Siamese–Davidson–hurdle model (E5): worse alone, and a negligible gain in a blend
   - swap duplicate augmentation
   - calibration (E7): the model is already calibrated
   - a general linear decision map (E6)
6. **A scientific result about ties (E5 ablation).** Ties need *both* "how similar are the two responses" and "what kind of prompt is it". Removing either input from the structured model's tie term lowers tie AP by about 0.007–0.009, with CIs excluding 0.
7. **I have to correct my own reference model.** The E1 "ES-ref" baseline holds out 15% of each training fold for early stopping, so it is weaker than the notebook booster. Gains in E2 to E8 measured against ES-ref are **overstated** relative to the notebook. §5 gives the corrected comparison against the notebook booster, and that is the one to cite.

---

## 1. E9 — Competition file parity and shift

Results: `results/e9_shift.json`, `results/e9b_shift_ablate.json`.

**Parity:** 26,132 rows; `row_id` is unique; every training column is present except the dataset's own `id`, which isn't a feature. Featurization is finite. 91.8% of competition prompts fall in the 10 most common training languages, vs 92.2% in training.

**Adversarial AUC (train vs competition) by feature block**

| Feature set | AUC |
|---|---|
| all 261 | **0.988** |
| without 10 global columns | 0.857 |
| without global + `ds_*` | 0.838 |
| without global + `ds_*` + `cat_*` | 0.700 |
| only A−B differences (`d_*`) | 0.676 |
| only `cat_*` | 0.726 |
| only prompt features | 0.585 |

**Largest single shifts (training median → competition median)**

| Column | Training | Competition | Note |
|---|---|---|---|
| `user_tokens` | 25 | 87 | SMD +0.90 |
| `user_tokens / prompt_token_count` | 1.00 | 3.65 | |
| `assistant_token_ratio` | 43.9 | 19.2 | |
| `cat_if_score` | 1 | 3 | |
| `assistant_tokens_total` | 1,384 | 1,876 | |

**Decision taken.** I dropped `user_tokens`, `assistant_tokens_total` and `assistant_token_ratio` from the final ranker. They are the most shifted columns and partly redundant. Dropping them costs nothing in-distribution: Δ log loss +0.0002 [−0.0001, +0.0005]; Δ tie AP −0.0001 [−0.0010, +0.0008] (E3, `shift_robust` arm).

**What this does *not* solve.** The rest of the shift (`cat_if_score`, response lengths, and every block) remains. Leaderboard scores may be well below in-distribution scores. Decision weights may also transfer imperfectly, although E6 shows they are robust to ±20% shifts in the minority priors (§9).

---

## 2. E1 — Learning curve, ceiling and how recognizable tie and both_bad are

Results: `results/e1_report.json`.

**Reference model ("ES-ref"):** LightGBM with the notebook `booster()` settings. The tree count comes from early stopping on a grouped 15% inner holdout, with TTA. Each fraction samples whole training prompt groups and is scored on the same 64,802 OOF rows.

| Train fraction | Rows per fit | Trees (median) | Log loss | Macro-AUC | Tie AUC | Tie AP | both_bad AUC | both_bad AP |
|---|---|---|---|---|---|---|---|---|
| 12.5% | 5.5k | 30 | 1.2208 | 0.6222 | 0.590 | 0.203 | 0.590 | 0.158 |
| 25% | 11k | 43 | 1.2127 | 0.6320 | 0.603 | 0.215 | 0.604 | 0.167 |
| 50% | 22k | 64 | 1.2061 | 0.6398 | 0.613 | 0.222 | 0.617 | 0.176 |
| 100% | 44k | 123 | 1.2015 | 0.6454 | 0.619 | 0.225 | 0.629 | 0.186 |

**Paired difference, 100% vs 50%**

| Measure | Δ [95% CI] |
|---|---|
| log loss | −0.0046 [−0.0056, −0.0037] |
| macro-AUC | +0.0056 [+0.0043, +0.0070] |
| tie AUC | +0.0059 [+0.0021, +0.0089] |
| **tie AP** | **+0.0024 [−0.0011, +0.0059]** |
| both_bad AUC | +0.0114 [+0.0077, +0.0150] |
| both_bad AP | +0.0092 [+0.0058, +0.0134] |

**Reading.**
- The curve is concave but has not flattened. The class that benefits most from more data is both_bad, not tie.
- Adding validation (+21% rows) should give a small extra gain. Extrapolating the curve suggests about +0.001–0.002 macro-AUC; this is a hypothesis.
- Tie AP is close to saturating. This fits label noise or missing information more than sample size as the cause.

**Can tie and both_bad be recognized? (ES-ref, OOF, nested diagonal weights)**

| | Tie | both_bad |
|---|---|---|
| AP (95% CI) | 0.225 [0.218, 0.232] | 0.186 [0.178, 0.194] |
| AP ÷ prevalence | 1.47× | 1.59× |
| F1 at the macro-F1 rule [CI] | 0.259 [0.251, 0.266] | 0.220 [0.212, 0.230] |
| Trivial "always this class" F1 | 0.265 | 0.209 |
| Precision among top 1% / 5% / 10% most likely rows | 0.386 / 0.285 / 0.254 | 0.347 / 0.246 / 0.219 |
| Lift among top 1% / 5% / 10% | 2.52 / 1.86 / 1.66 | 2.98 / 2.11 / 1.88 |
| Recall at precision ≥ 2× prevalence | 6.7% | 14.7% |

Pooled no-winner (tie ∪ both_bad): precision is 0.54 among the top 1% of rows (2.0× its base rate) and 0.43 among the top 5%.

**Conclusion.** Under the operational definition from the research plan:
- **both_bad passes** all three criteria, but only modestly.
- **Tie fails the F1 criterion.** Its F1 cannot be distinguished from always predicting tie. It does have a small subset of rows where it can be recognized with useful precision (top 1–2% of scores, precision 0.33–0.39).

---

## 3. E2 — Booster capacity and regularization

Results: `results/e2_report.json`.

Each configuration uses grouped inner early stopping and TTA, and is compared with ES-ref on the same folds. ⚠ ES-ref is handicapped; see §5.

| Configuration | Log loss | Macro-AUC | Tie AP | both_bad AP | Δ log loss vs ES-ref | Δ tie AP | Δ both_bad AP |
|---|---|---|---|---|---|---|---|
| swap duplicate augmentation | 1.2010 | 0.6455 | 0.2239 | 0.1846 | −0.0005 [−0.0012, +0.0002] | −0.0010 [−0.0034, +0.0013] | −0.0010 [−0.0039, +0.0016] |
| 15 leaves, min_child 100 | 1.2008 | 0.6465 | 0.2261 | 0.1872 | −0.0007 [−0.0013, −0.0002] | +0.0013 [n.s.] | +0.0016 [n.s.] |
| 63 leaves, min_child 100 | 1.2004 | 0.6469 | 0.2260 | 0.1871 | −0.0011 [−0.0018, −0.0005] | +0.0011 [n.s.] | +0.0015 [n.s.] |
| min_child 300, L2 10 | 1.2001 | 0.6472 | 0.2264 | 0.1859 | −0.0014 [−0.0021, −0.0007] | +0.0015 [n.s.] | +0.0004 [n.s.] |
| feature fraction 0.5 | 1.2014 | 0.6455 | 0.2259 | 0.1875 | −0.0001 [n.s.] | +0.0011 [n.s.] | +0.0019 [n.s.] |
| extra-trees | 1.2001 | 0.6473 | 0.2287 | 0.1871 | −0.0014 [−0.0021, −0.0004] | +0.0039 [+0.0013, +0.0068] | +0.0016 [n.s.] |
| learning rate 0.02 | 1.1997 | 0.6477 | 0.2276 | 0.1889 | −0.0018 [−0.0024, −0.0013] | +0.0027 [+0.0007, +0.0045] | +0.0033 [+0.0012, +0.0056] |
| **comboA** (lr 0.02, extra-trees, min_child 300, L2 10) | **1.1985** | **0.6495** | 0.2287 | 0.1892 | **−0.0030 [−0.0038, −0.0020]** | +0.0039 [+0.0009, +0.0064] | +0.0037 [+0.0001, +0.0070] |
| comboB (lr 0.02, extra-trees, 15 leaves, min_child 100) | 1.1989 | 0.6489 | 0.2287 | 0.1899 | −0.0026 | +0.0039 | +0.0043 |
| comboC (comboA + feature fraction 0.5) | 1.1988 | 0.6492 | 0.2288 | 0.1886 | −0.0027 | +0.0040 | +0.0031 |

**Selected: comboA.** The three combinations are within noise of one another. Choosing among 10 configurations on the same OOF data is mildly optimistic.

Swap duplicate augmentation gives no gain, which replicates notebook cell 96. TTA alone is enough.

---

## 4. E3 — Pair-distance, similarity and both-failure features (on comboA)

Results: `results/e3_report.json`. Every Δ is relative to comboA.

| Arm | Added columns | Δ log loss | Δ tie AP | Δ both_bad AP | Δ S1 AUC (decisive vs no-winner) |
|---|---|---|---|---|---|
| `absd` (|d_k| for 45 pairs) | +45 | +0.0006 [+0.0002, +0.0010] | +0.0011 [n.s.] | −0.0018 [−0.0033, −0.0006] | −0.0009 [−0.0019, −0.0000] |
| `agg` (L1/L2/max style distance, number of equal features, number both-zero, length closeness) | +7 | +0.0001 [n.s.] | +0.0002 [n.s.] | −0.0002 [n.s.] | −0.0004 [n.s.] |
| `eff` (both refusing / near-empty / truncated; both short for a detailed request; both lacking code for a code request; both long for a brief request) | +8 | +0.0002 [n.s.] | +0.0007 [n.s.] | +0.0008 [n.s.] | −0.0001 [n.s.] |
| all blocks | +60 | +0.0008 [+0.0004, +0.0011] | +0.0011 [n.s.] | −0.0016 [−0.0032, −0.0001] | −0.0018 [−0.0030, −0.0008] |
| `shift_robust` (drop 3 shifted columns) | −3 | +0.0002 [n.s.] | −0.0001 [n.s.] | −0.0006 [n.s.] | −0.0002 [n.s.] |

comboA's S1 AUC (OOF) is 0.5997.

**Verdict: null.** Explicit |d| features slightly *hurt*, replicating cell 93. The hypothesis that "trees can't form sums of many differences" was reasonable, but these aggregates add no usable information. The features are saturated for the no-winner decision.

---

## 5. E2b — Correcting the reference: early-stopping data loss

The first validation check (§11) showed that FINAL did **not** beat the notebook's plain booster (`booster()`, 400 trees, no early stopping). The cause: ES-ref and comboA early-stop on 15% of each training fold, so they train on 85% of the rows, while the notebook booster trains on 100%.

In OOF, comboA vs the notebook booster was log loss −0.0020 [−0.0031, −0.0008], macro-AUC +0.0026, with tie and both_bad AP not significant. In other words, **part of comboA's apparent gain over ES-ref was just recovering ES-ref's handicap.**

**Fix (rule fixed before looking at results):** use n_trees = early-stopping best iteration ÷ 0.85, then refit on 100% of the training rows. Results in `results/e2b_report.json` (single seed each):

| Δ, full-refit comboA minus … | Log loss | Macro-AUC | Tie AP | both_bad AP | Nested macro-F1 |
|---|---|---|---|---|---|
| … comboA early-stopped on 85% | −0.0014 [−0.0019, −0.0010] | +0.0015 [+0.0009, +0.0021] | +0.0013 [−0.0000, +0.0025] | +0.0024 [+0.0008, +0.0041] | +0.0030 [+0.0010, +0.0050] |
| **… notebook booster** | **−0.0030 [−0.0040, −0.0019]** | **+0.0037 [+0.0022, +0.0050]** | +0.0026 [−0.0009, +0.0061] | +0.0026 [−0.0007, +0.0060] | **+0.0034 [+0.0005, +0.0063]** |

This **passes the pre-registered log-loss bar** against the notebook booster, which is the honest baseline. Minority AP moves by about +0.0026, below the +0.005 bar and not significant.

---

## 6. E4 — Specialist heads for tie and both_bad (alternative A2), fair re-test

Results: `results/e4_report.json`.

**Setup:**
- Two binary LightGBM heads, one for tie and one for both_bad. They use comboA-style regularization and their own grouped early stopping; best iterations were 237–543 for tie and 355–782 for both_bad.
- Inputs are swap-invariant only (symmetric features, context features, and |d|).
- Combination: z_c = log P_flat,c + a_c · logit(h_c) + b_c for the two minority classes, with a and b fitted by negative log-likelihood (nested).

| | Tie AUC | Tie AP | both_bad AUC | both_bad AP |
|---|---|---|---|---|
| Specialist head alone | 0.6210 | 0.2277 | 0.6349 | 0.1860 |
| Flat ranker's own column | 0.6233 | 0.2292 | 0.6365 | 0.1888 |

The fitted head coefficients are a ≈ (−0.03, +0.05), so the stacker essentially ignores the heads. The stacked model's log loss is unchanged (+0.0000), tie AP −0.0003 [−0.0004, −0.0001], and nested F1 +0.0010 [+0.00004, +0.0020], far below the bar.

**Verdict: settled negative.** Dedicated invariant heads with their own capacity rank tie and both_bad slightly *worse* than the shared multiclass model, and add nothing in a stack. Together with cell 93, specialization is not a useful direction for this feature set.

---

## 7. E5 — Structured latent-utility model (alternative A1)

Results: `results/e5_report.json`.

**Model:**
- A Siamese per-response encoder (MLP, 64 units) produces a utility u and an acceptability score q for each response.
- both_bad is a hurdle: σ(MLP(context, q_A+q_B, max q, min q, h_A+h_B)).
- Otherwise a Davidson-style tie: softmax(Δ/2, −Δ/2, ν).
- Trained with AdamW and grouped inner early stopping (11–14 epochs).
- Swap equivariance is **exact**: the maximum violation measured was 0.0.

| Variant (inputs to the tie term ν) | Log loss | Macro-AUC | Tie AUC | Tie AP | both_bad AP | Δ log loss vs ranker |
|---|---|---|---|---|---|---|
| full (context, |Δ|, h_A+h_B, |h_A−h_B|) | 1.2070 | 0.6398 | 0.6121 | 0.2200 | 0.1766 | +0.0087 [+0.0073, +0.0100] |
| context only (no closeness information) | 1.2096 | 0.6366 | 0.6016 | 0.2129 | 0.1782 | +0.0112 |
| closeness only (no prompt context) | 1.2095 | 0.6375 | 0.6057 | 0.2114 | 0.1739 | +0.0111 |

**Ablation vs the full variant**

| Removed | Δ tie AP | Δ log loss |
|---|---|---|
| closeness information | −0.0071 [−0.0100, −0.0037] | +0.0025 [+0.0015, +0.0035] |
| prompt context | −0.0085 [−0.0132, −0.0037] | +0.0025 [+0.0013, +0.0036] |

**Scientific result.** Tie votes depend on *both* how similar the two responses are and what kind of prompt it is; neither alone is enough. This refines both views in the literature: "draws reflect query properties" and "draws reflect closeness".

**Blend with the ranker** (log-linear weight 0.15–0.20, nested): log loss −0.0005 [−0.0007, −0.0002]; tie AP +0.0003 (n.s.); nested F1 +0.0007 (n.s.). **Not adopted.** The gain is below the bar and would double the pipeline's complexity.

---

## 8. E8 — Seed ensemble

Results: `results/e8_seeds_report.json`.

Five seeds of comboA (shift-robust columns) vs one seed: log loss −0.0003 [−0.0005, −0.0002], macro-AUC +0.0004 [+0.0002, +0.0007], tie AP +0.0006 [+0.0000, +0.0011]. A small, reliable variance reduction; kept because it is cheap.

---

## 9. E6 — Decision layer (frozen ranker, early-stopped version, OOF, nested)

Results: `results/e6_report.json`.

| Rule | Macro-F1 [CI] | Tie P / R / F1 | both_bad P / R / F1 | Predicted share (tie / both_bad) | Δ vs diagonal [CI] |
|---|---|---|---|---|---|
| argmax | 0.2934 [0.2908, 0.2961] | 0.365 / 0.035 / 0.063 | 0.427 / 0.011 / 0.022 | 0.015 / 0.003 | −0.0776 |
| divide by prior | 0.3617 [0.3584, 0.3655] | 0.228 / 0.377 / 0.284 | 0.189 / 0.361 / 0.248 | 0.253 / 0.223 | −0.0093 [−0.0122, −0.0066] |
| match training class shares | 0.3717 [0.3681, 0.3755] | 0.249 / 0.247 / 0.248 | 0.216 / 0.217 / 0.216 | 0.152 / 0.117 | +0.0006 [−0.0010, +0.0021] |
| **diagonal weights** (notebook method) | **0.3711 [0.3670, 0.3749]** | 0.245 / 0.259 / 0.252 | 0.215 / 0.220 / 0.218 | 0.162 / 0.119 | — |
| general 4×4 linear map | 0.3723 [0.3684, 0.3761] | 0.244 / 0.285 / 0.263 | 0.207 / 0.240 / 0.222 | 0.179 / 0.135 | +0.0012 [−0.0005, +0.0026] |

- **Optimism of tuning without nesting:** 0.37137 non-nested vs 0.37107 nested, a gap of 0.0003. Weight tuning barely overfits with 65k OOF rows.
- **Robustness to class-prior changes.** Fixed weights [1, 0.90, 1.82, 2.22], with tie and both_bad priors scaled by ×0.8 / 1.0 / 1.2 through row reweighting: macro-F1 ranges from 0.3688 to 0.3722, a spread of 0.0034. The rule is not fragile.
- **Verdict:** keep diagonal weights from the full training OOF. A linear map or share-matching are equivalent within noise.
- **Note:** dividing by the prior gives the best *tie* F1 (0.284) but a worse macro-F1. If the goal were tie recall rather than macro-F1, that rule would be preferable.

---

## 10. E7 — Calibration

Results: `results/e7_report.json`.

The raw out-of-fold expected calibration error is already low: 0.0074 / 0.0077 / 0.0045 / 0.0065 for model_a / model_b / tie / both_bad.
- Temperature scaling: Δ log loss +0.00001 (n.s.).
- Vector scaling: Δ log loss −0.00007 (n.s.); nested F1 +0.0011 [+0.00004, +0.0022], far below the bar.

**Verdict: not adopted.** The booster's probabilities are already calibrated.

---

## 11. Validation checks (the only uses of validation)

Every pipeline is trained on TRAIN only. Decision weights come from each pipeline's own TRAIN OOF, never from validation.

**Check 1** (`results/gate_validation.json`), pipelines as frozen at the time:

| | Notebook booster | ES-ref | FINAL (comboA early-stopped on 85%, 5 seeds) |
|---|---|---|---|
| Log loss | 1.1892 | 1.1913 | 1.1895 |
| Macro-AUC | 0.6537 | 0.6524 | 0.6547 |
| Macro-F1 (OOF weights) | 0.3818 | 0.3818 | 0.3818 |
| Argmax macro-F1 | 0.3070 | 0.2967 | 0.3014 |
| Tie AP / both_bad AP | 0.2328 / 0.2035 | 0.2320 / 0.2026 | 0.2348 / 0.1962 |

FINAL minus notebook booster: macro-F1 +0.0000 [−0.0066, +0.0064]; log loss +0.0003 [−0.0018, +0.0026]. **No improvement.** This led to the E2b investigation (§5).

**Check 2, declared** (`results/gate_validation_v2.json`): FINAL-v2 = comboA refit on 100% of train with trees = early-stopping iterations ÷ 0.85, 5 seeds, shift-robust columns. Weights from the OOF of the same recipe: [1, 0.90, 1.82, 2.22].

| | FINAL-v2 | Notebook booster | Δ [95% CI] |
|---|---|---|---|
| Log loss | 1.1884 | 1.1892 | −0.0009 [−0.0028, +0.0013] |
| Macro-AUC | **0.6557** | 0.6537 | +0.0019 [−0.0009, +0.0044] |
| Macro-F1 | **0.3824** [0.3740, 0.3912] | 0.3818 | +0.0007 [−0.0055, +0.0069] |
| Tie AUC / AP | 0.6230 / 0.2350 | 0.6211 / 0.2328 | AP +0.0022 [−0.0052, +0.0082] |
| both_bad AUC / AP | 0.6442 / 0.2007 | 0.6403 / 0.2035 | AP −0.0028 [−0.0110, +0.0054] |
| Tie P / R / F1 | 0.251 / 0.247 / 0.249 | 0.249 / 0.240 / 0.244 | |
| both_bad P / R / F1 | 0.236 / 0.247 / 0.242 | 0.239 / 0.244 / 0.241 | |
| Tie F1 minus trivial (0.258) | −0.009 | −0.014 | |
| both_bad F1 minus trivial (0.210) | +0.032 | +0.031 | |

**FINAL-v2 confusion matrix on validation** (rows = true, columns = predicted A / B / tie / both_bad):

| True | A | B | tie | both_bad |
|---|---|---|---|---|
| A | 2811 | 1040 | 645 | 527 |
| B | 1456 | 2463 | 668 | 558 |
| tie | 738 | 594 | 507 | 210 |
| both_bad | 574 | 443 | 203 | 401 |

**Reading.** Every ranking measure points the same way as in OOF, except both_bad AP, but no validation difference is significant. The OOF effect (about +0.003 F1, +0.004 AUC) is smaller than the validation CI width (about ±0.006 F1). The improvement over the notebook baseline is **real in OOF (65k rows) but too small to confirm on 13.8k rows**. That is expected given the minimum effect sizes in the research plan.

Using validation twice adds mild optimism. FINAL-v2's validation macro-AUC (0.6557) happens to equal the notebook's best previously reported value (5-seed + TTA, cell 95).

---

## 12. What this means for the four-class goal

| Question | Answer from the evidence |
|---|---|
| Is the imbalance the problem? | No. Calibrated probabilities with the right decision rule recover all of the 0.29 → 0.37 macro-F1 gap. Every training-side fix is equivalent to the rule. |
| Can model architecture fix tie and both_bad? | Not with these features. Six families now tie or lose against a regularized flat GBDT: hierarchical, invariant hierarchy, ordinal, MoE (notebook); specialist heads (E4); structured Davidson model (E5). |
| Can new functions of the existing columns help? | Not the ones tested (E3), and none in the notebook's Section 1. |
| Would more data help? | Yes, modestly, and more for both_bad than tie (E1). Refitting on train + val is justified. |
| Is tie recognizable? | Only in a small subset: the top 1–2% of tie scores have precision 0.33–0.39 (2.2–2.5× lift). Overall tie-F1 cannot be told apart from always predicting tie. |
| Is both_bad recognizable? | Modestly. AP is 1.6–1.7× its prevalence, F1 is +0.01 to +0.03 above trivial, and the top 1% have 3× lift. |
| What drives ties? | Both closeness of the two responses and prompt context (E5 ablation). |

---

## 13. Recommended final pipeline (for your approval; not yet run on test)

1. **Features:** `X_all` minus `user_tokens`, `assistant_tokens_total`, `assistant_token_ratio` (258 columns).
2. **Model:** LightGBM multiclass, comboA (lr 0.02, extra-trees, min_child_samples 300, L2 10, 31 leaves, subsample 0.8, colsample 0.8). **5 seeds**, swap-symmetrized by TTA.
3. **Tree count:** grouped 15% early stopping to find the best iteration, then a refit on 100% of the rows with iterations ÷ 0.85.
4. **Final fit on train + val**, as you approved. The tree count should then come from early stopping on train + val with a grouped holdout.
5. **Decision weights:** diagonal, tuned on **OOF predictions over train + val** from grouped 5-fold CV of the same recipe, as your rule requires. This needs one more OOF run (~10 min).
6. **Evaluation:** notebook cells 169 and 173 together, **once**, through `final_report`. Then one competition submission plus at most one sanity check.
7. **Report:** the contribution card should include every arm above, including the null results, the "meaningful recognition" table, the learning curve, the E5 tie ablation and the competition shift finding.

**Expected test results (prediction, not evidence):** macro-F1 about 0.37–0.39 and macro-AUC about 0.65–0.66 on the notebook test split. The leaderboard will likely score lower because of the shift in §1.

---

## 14. Reproducibility

All code is in `arena_lab/`. Each script caches its out-of-fold predictions in `results/oof_*.npz` and writes a JSON report.

| File | Purpose |
|---|---|
| `features.py` | Exact replica of the notebook protocol and features (cells 7, 8, 12, 14, 19, 22, 24). No test accessor. |
| `harness.py` | Folds, metrics panel, fast metrics, paired group bootstrap, OOF engine with TTA, nested decision rule |
| `e1_learning_curve.py`, `e2_tuning.py`, `e2b_full_refit.py`, `e3_pair_features.py`, `e4_specialists.py`, `e5_structured.py`, `e6_decision.py`, `e7_calibration.py`, `e8_seeds.py`, `e9_shift.py`, `e9b_shift_ablate.py` | Individual experiments |
| `gate_validation.py`, `gate_validation_v2.py` | The two declared validation checks |

Usage: `python <script>.py data/slim.parquet [args]`.

Per-run timings are printed by each script. A full 5-fold comboA run takes about 2–2.5 minutes on 2 cores.
