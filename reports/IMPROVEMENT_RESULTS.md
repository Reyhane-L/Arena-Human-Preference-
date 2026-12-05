# Improvement Experiments: Results (E10–E13)

**Date:** 2026-12-02. This follows `IMPROVEMENT_IDEAS.md`. Approvals for all three decisions came on 2026-12-02 at 16:18: transductive features, shift-motivated feature selection, and post-hoc reporting with at most one extra submission.

**Protocol**
- Selection used grouped 5-fold CV on **TRAIN only**, with the same folds as E1–E9, paired prompt-group bootstrap, and the pre-registered adoption bar.
- Validation was used **once more** (its third use, declared and with the rule written in advance), for the single adopted variant.
- The train + validation CV gives the honest estimate and the final weights, as in Stage 1.
- **The notebook test split was not used.** No label of any competition row was used or estimated. The competition file served only for label-free features and for shift measurement.

---

## 0. Process disclosure (read first)

When I started after your approval, the workspace already held experiment scripts and results for E10 and E11, plus the E12 script. They were created between 15:18 and 16:18, that is **after my ideas report and before your approval arrived**. One run was still in progress. They implement exactly the experiments proposed in `IMPROVEMENT_IDEAS.md`. I cannot account for them from this conversation, so I did not take them on trust:
- **Code review.** The scripts use only TRAIN rows (E10, E11) or TRAIN + VAL (E12). None reads the notebook test split or uses validation for selection. The fingerprint uses neither labels, `prompt_group` nor `id`. Every column used exists.
- **Reproduction.** I refit fold 0 of the cached A1_count run from scratch. The predictions are identical (maximum absolute difference 0.0).
- **Pre-registration timing.** The rule for the shift-related column drops (`results/e10_C1_rule_preregistered.txt`) is timestamped 15:54, before the first such result (15:58). A note there adopting the count feature was written after the A1 results were seen. I re-derived that decision myself (§2).
- **Shared file change.** `harness.py` gained an optional argument with backward-compatible defaults, so earlier results are unaffected.

All later steps (E10 report, E11 on A1, E13, E12 runs, the notebook changes) were done after your approval.

---

## 1. Summary

| Result | Kind | Evidence |
|---|---|---|
| **v2 = v1 + one repeated-prompt feature** improves both_bad ranking and macro-F1 in CV | **Genuine improvement (modest)** | Training-only CV: both_bad AP +0.0092 [+0.0057, +0.0140] (passes the bar), nested F1 +0.0032 [+0.0013, +0.0055]. Train + val CV, 5 seeds: nested F1 **0.3801 vs 0.3766, +0.0035 [+0.0017, +0.0054]** |
| The validation check agrees on ranking, not on macro-F1 | Mixed confirmation | both_bad AP +0.0026, log loss −0.0007 (right direction, not significant); macro-F1 −0.0028 [−0.0069, +0.0015] |
| The leaderboard effect is expected to be about zero | Expectation, not measured | Only 8.6% of competition rows have a repeated fingerprint (training: about 15%); the gain sits almost entirely on those rows |
| 23% of the remaining tie variance and 32% of the remaining both_bad variance is shared within a prompt | Exploratory finding | ICC of out-of-fold residuals on 2,382 repeated-prompt groups |
| Per-bucket decision weights | Negative | −0.0026 [−0.0043, −0.0009] |
| Richer prompt-cluster features | Null vs the count alone | +0.0008 [−0.0011, +0.0026] |
| Dropping shift-heavy blocks | Negative (no block qualifies) | `cat_*` carries most of the shift but also tie/both_bad signal |
| Minimax decision weights | Robustness only, not adopted | Worst-case F1 over ±30% class-mix changes +0.002; nominal −0.0002 (n.s.) |
| **Tie is still not recognized above its trivial level** | Unchanged limitation | Tie F1 0.264 vs trivial about 0.264 |

---

## 2. E10: prompt-cluster features (A1) and shift-related column drops (C1)

**Setup.** TRAIN rows, grouped 5-fold CV, frozen v1 recipe, 2 seeds per arm, seed-averaged, paired against the base (v1 recipe).
- The cluster features are computed **within each fold** ("file", about 13k rows), for training and held-out rows alike, so a held-out row never sees training-fold rows.
- File-size check: features recomputed in about 26k-row files (the competition file's size) give the same held-out scores to 3–4 decimals.

| Arm | Δ log loss | Δ tie AP | Δ both_bad AP | Δ no-winner AUC | Δ nested F1 | Passes bar |
|---|---|---|---|---|---|---|
| A1_count (1 feature) | −0.0019 [−0.0026, −0.0012] | +0.0008 [+0.0001, +0.0016] | **+0.0092 [+0.0057, +0.0140]** | +0.0018 [+0.0007, +0.0030] | +0.0032 [+0.0013, +0.0055] | yes |
| A1_full (count + 9 cluster aggregates) | −0.0021 [−0.0030, −0.0012] | +0.0012 [−0.0001, +0.0024] | +0.0111 [+0.0063, +0.0169] | +0.0015 [−0.0000, +0.0032] | +0.0040 [+0.0016, +0.0065] | yes |
| drop global formatting columns | +0.0003 [+0.0001, +0.0006] | −0.0002 (n.s.) | −0.0008 (n.s.) | −0.0001 (n.s.) | −0.0006 (n.s.) | no |
| drop `ds_*` block | +0.0018 [+0.0014, +0.0022] | −0.0017 [−0.0025, −0.0009] | −0.0009 [−0.0017, −0.0000] | −0.0009 | −0.0032 [−0.0050, −0.0011] | no |
| drop `cat_*` block | +0.0025 [+0.0019, +0.0031] | −0.0040 [−0.0061, −0.0018] | −0.0039 [−0.0065, −0.0015] | −0.0021 | −0.0040 [−0.0063, −0.0015] | no |
| drop global + `ds_*` | +0.0019 [+0.0015, +0.0023] | −0.0018 | −0.0008 (n.s.) | −0.0012 | −0.0019 (n.s.) | no |

Base, 2 seeds: log loss 1.1971, tie AP 0.2303, both_bad AP 0.1914, nested F1 0.3736.

**Choosing between the two passing arms.** A1_full minus A1_count is nested F1 +0.0008 [−0.0011, +0.0026], log loss −0.0002 [−0.0007, +0.0002] and both_bad AP +0.0019 [−0.0008, +0.0050], none significant. **I adopt A1_count, a single feature, for parsimony.** It also adds less to the shift (below).

**Where the gain comes from (A1_count vs base, out-of-fold):**

| Rows | n | Log loss | both_bad AP | Mean P(both_bad) vs observed | Mean P(tie) vs observed |
|---|---|---|---|---|---|
| with a repeated fingerprint in their file | 9,835 | 1.2505 → **1.2395** | 0.266 → 0.277 | 0.119 → 0.145 (obs 0.160) | 0.152 → 0.147 (obs 0.143) |
| singletons | 54,967 | 1.1876 → 1.1873 | 0.175 → 0.176 | 0.116 → 0.111 (obs 0.109) | 0.153 → 0.154 (obs 0.155) |

The feature mainly corrects the under-prediction of both_bad on repeated prompts, and slightly recalibrates singletons.

**Shift (C1).** Adversarial AUC, train vs competition, on 258 columns with the same classifier for every arm:

| Feature set | AUC |
|---|---|
| base | 0.861 |
| + count feature | 0.866 |
| + full cluster features | 0.867 |
| − global formatting | 0.860 |
| − `ds_*` | 0.855 |
| − `cat_*` | **0.756** |
| − global − `ds_*` | 0.840 |

These numbers are not comparable with the 0.988 of E9, which used all 261 columns.

Under the rule fixed in advance, **no block qualifies**. The `cat_*` block is the main remaining source of shift, which fits the later-turn hypothesis since category labels would be assigned with conversation context. But it also carries real tie and both_bad signal, and dropping it costs −0.004 macro-F1 in-distribution. Whether that trade would pay off on the leaderboard cannot be measured without labels, so the block stays. This is a documented finding, not a correction.

---

## 3. E11: decision layer and prompt-level variance (TRAIN out-of-fold, no training)

| Analysis | On base | On A1_count |
|---|---|---|
| A2, per-bucket decision weights (bucket = repeat count) | −0.0003 [−0.0012, +0.0008] | **−0.0026 [−0.0043, −0.0009]** |
| B3, minimax weights: worst-case macro-F1 over tie and both_bad prevalence ×{0.7, 1.0, 1.3} | 0.3674 → 0.3688 | 0.3704 → 0.3724 |
| B3, minimax weights: change at the nominal class mix | −0.0007 [−0.0022, +0.0005] | −0.0002 [−0.0020, +0.0013] |
| B1, share of remaining variance within a prompt (ICC of residuals; 2,382 groups, 6,742 rows) | tie 0.232, both_bad 0.324 | tie 0.231, both_bad 0.318 |

How to read these:
- **Per-bucket weights over-fit.** Once the model knows the repeat count, a separate rule per bucket only adds noise.
- **Minimax weights** buy a little robustness to an unknown class mix without estimating it. They are not adopted, because they cost nothing measurable but also gain nothing at the training mix. They remain a defensible option if robustness on the leaderboard is the priority.
- **The variance share is the main scientific finding of this round.** Even after the model, about a quarter of the remaining tie variance and a third of the remaining both_bad variance is shared by battles on the same prompt (and plausibly the same voter). The count feature removes almost none of it (0.324 → 0.318).
  - What drives tie and both_bad is largely a latent property of the prompt or voter that these columns don't measure.
  - This is why tie stays at its trivial F1 level, and it puts a ceiling on any model of these features.
  - Caveat: an ICC on binary residuals is descriptive, and repeated-prompt groups are not a random sample of battles.

---

## 4. E13: declared validation confirmation (third use)

The rule was written before the run (`results/e13_val_confirmation_rule.txt`). v2 was trained on TRAIN only (5 seeds) with weights from its own TRAIN out-of-fold predictions, and compared paired against FINAL_v2 from the second validation check.

| | v2 (count feature) | FINAL_v2 (v1 recipe) | Δ [95% CI] |
|---|---|---|---|
| Macro-F1 | 0.3796 [0.3710, 0.3884] | 0.3824 | −0.0028 [−0.0069, +0.0015] |
| Log loss | 1.1877 | 1.1884 | −0.0007 [−0.0017, +0.0004] |
| Macro-AUC | 0.6568 | 0.6557 | +0.0011 [−0.0005, +0.0026] |
| Tie AP | 0.2348 | 0.2350 | −0.0003 [−0.0017, +0.0012] |
| both_bad AP | 0.2032 | 0.2007 | +0.0026 [−0.0037, +0.0095] |
| Tie F1 / both_bad F1 | 0.265 / 0.220 | 0.249 / 0.242 | |
| Log loss on the 2,110 repeated-fingerprint rows | 1.2223 | 1.2268 | |
| Mean P(both_bad) on those rows (observed 0.153) | 0.141 | 0.116 | |

**Verdict by the pre-written rule: CONFIRMED** on ranking and calibration (right direction, no interval on the wrong side).

**Not confirmed: macro-F1**, which went the other way by a non-significant amount. Per-class F1 also moved in opposite directions: tie up, both_bad down. On 13.8k rows these swings are within noise. The macro-F1 claim therefore rests on the CV over 64.8k and 78.6k rows, not on validation.

---

## 5. E12: v2 on train + validation (as in Stage 1)

5 seeds × 5 grouped folds over 78,640 rows. The feature is computed within each fold file (about 15.7k rows).

| Out-of-fold, 5-seed ensemble | v2 | v1 (Stage 1) | Δ [95% CI] |
|---|---|---|---|
| **Nested macro-F1** | **0.3801 [0.3764, 0.3834]** | 0.3766 | **+0.0035 [+0.0017, +0.0054]** |
| Log loss | 1.1926 | 1.1944 | −0.0018 [−0.0023, −0.0014] |
| Macro-AUC | 0.6552 | 0.6530 | +0.0023 [+0.0017, +0.0030] |
| Tie AP | 0.2339 | 0.2329 | +0.0011 [+0.0006, +0.0015] |
| both_bad AP | 0.2041 | 0.1961 | +0.0081 [+0.0052, +0.0112] |
| No-winner AUC | 0.6053 | 0.6035 | +0.0017 [+0.0008, +0.0026] |
| Tie F1 / both_bad F1 (nested) | 0.264 / 0.236 | 0.261 / 0.228 | trivial levels about 0.264 / 0.209 |

The final decision weights for v2 land on the same grid points as v1's: [1, 0.9955, 2.009, 2.4553].

**Final v2 model and candidate submission** (`results/final_model_v2/`):
- **Trees per seed:** 829, 685, 1014, 786, 876.
- **Labels changed vs v1 on the competition file:** 1,320 of 26,132 (5.1%), of which only 323 are on the 2,242 rows with a repeated fingerprint.
- **Predicted shares:** model_a 33.9%, model_b 33.2%, tie 20.0%, both_bad 12.9% (v1 had 13.7% both_bad).
- **File checks:** the format matches `sample_submission.csv`. MD5 is `e0ba477e5a1519536371017d1f3d8dd1`.

**Expected leaderboard effect: about zero, possibly slightly negative or positive.** The competition file has half the training share of repeated prompts, and most of v2's label changes there are on singletons. On singletons, v2 is only a small recalibration with no measurable in-distribution gain (log loss 1.1876 → 1.1873). The later-turn shift adds more uncertainty.

---

## 6. Recommendation

1. **Model of record.** v1 stays the method reported through `final_report`, the only test evaluation. v2 is reported as **post-hoc CV evidence**: a modest, statistically supported gain in both_bad ranking and in-distribution macro-F1 (+0.0035), with a validation check that agreed on ranking but not on macro-F1.
2. **The one extra leaderboard submission, decided now, before any score is seen: submit `submission_v2.csv` once.** CV over 78.6k rows is stronger evidence than validation over 13.8k, so v2 is the better-supported model. Do not tune or resubmit based on its score.
   - The platform ranks each person by whichever submission scores best on the public 30%. Having two submissions therefore adds a small, unavoidable selection effect. Mention this when you report the leaderboard number.
3. **For the contribution card:** the variance-share result (§3) and the `cat_*` shift finding (§2) are the most informative additions. They explain *why* tie and both_bad stay hard, which the grading rubric values more than a small gain.

## 7. Limitations

- **Two seeds per arm** in the training-only screening, and five in the train + val CV.
- **The feature is transductive.** Its value depends on the other rows of the file, and the competition file has fewer repeats than training.
- **Collisions.** The fingerprint also groups different short prompts that happen to have identical features. That is part of what it measures.
- **Validation** has now been used three times, all declared.
- **No test-split evidence for v2**, by design.
- **Leaderboard effects are unmeasured** and expected to be small.

## 8. Files

| File | Purpose |
|---|---|
| `e10_cluster.py`, `e10_report.py` | Cluster features, shift arms and their report (`results/e10_report.json`, `e10_C1_rule_preregistered.txt`) |
| `e11_decision_icc.py` | Per-bucket weights, minimax weights, residual ICC (`results/e11_*.json`) |
| `e13_val_confirmation.py` | Validation confirmation (`results/e13_val_confirmation_rule.txt`, `results/e13_val_confirmation.json`) |
| `e12_v2_trainval.py` | Train + val CV, report and final fit (`results/e12_v2_report.json`, `results/final_model_v2/`) |
| `cell_v2_posthoc.py` | The notebook cell, verified to reproduce the lab feature exactly |
| `arena-preference-project_FINAL_v2.ipynb` | Your executed notebook plus §7.4b (2 new cells after cell 179) and a labelled post-hoc addendum to the contribution card. Cells 0–179 and all later cells are unchanged. |
| `FROZEN_PIPELINE.json` | v1 spec unchanged; v2 recorded under `v2_posthoc_2026-12-02` |
