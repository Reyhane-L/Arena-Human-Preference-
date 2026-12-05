# Final Report: Frozen Pipeline, Results and Model Selection

**Date:** 2026-12-02. **Task:** 4-class prediction of Chatbot-Arena votes (model_a, model_b, tie, both_bad) from 261 hand-built features. Graded by macro-F1, on the notebook test split and on a live leaderboard.

Companion files: `MODEL_RESEARCH_AND_SELECTION.md` (research plan), `EXPERIMENT_RESULTS.md` (E0–E9 and validation checks), `FROZEN_PIPELINE.json` (machine-readable spec and run record), `final_pipeline.py`, `stage1_cv_trainval.py`, `stage3_train_final.py`.

---

## 1. Result

**Notebook test split, one evaluation through `final_report` (cell 173):**

| Method | Accuracy | Macro-F1 | Macro-AUC | Tie recall | Tie pred. share | both_bad recall | both_bad pred. share | Invariance |
|---|---|---|---|---|---|---|---|---|
| majority class | 0.3676 | 0.1344 | 0.5000 | 0.000 | 0.000 | 0.000 | 0.000 | n/a |
| logistic regression, argmax | 0.4614 | 0.2812 | 0.6346 | 0.022 | 0.009 | 0.010 | 0.005 | 0.0496 |
| boosting + swap aug. + TTA, argmax | 0.4738 | 0.3024 | 0.6483 | 0.038 | 0.016 | 0.027 | 0.010 | 0.0000 |
| + tuned decision weights (validation) | 0.4281 | 0.3691 | 0.6483 | 0.230 | 0.140 | 0.268 | 0.154 | 0.0000 |
| boosting + balanced class weights | 0.3918 | 0.3615 | 0.6406 | 0.366 | 0.247 | 0.318 | 0.196 | 0.0518 |
| **MY METHOD (frozen pipeline)** | 0.4273 | **0.3747** | **0.6546** | 0.297 | 0.180 | 0.246 | 0.138 | 0.0000 |

Fit time: 1,615 s on Colab (479 s in the lab on 2 cores).

How to read it:
- MY METHOD is the best row on macro-F1 and macro-AUC. The margin over the strongest baseline (tuned weights) is **+0.0056 macro-F1 and +0.0063 macro-AUC.** I could not compute a confidence interval for these differences, because the test predictions and labels were not available to me by design. For scale, the validation check had a 95% interval of about ±0.009 for macro-F1 on 13.8k rows. **The F1 margin is therefore within the single-split noise.** The AUC margin is more believable, since it is in line with the out-of-fold gains reported earlier (about +0.004).
- The test macro-F1 (0.3747) lies inside the interval predicted from the 78,640-row out-of-fold CV: 0.3766 [0.3733, 0.3799]. That is the pre-stated expectation (EXPERIMENT_RESULTS §13: about 0.37–0.39).
- **Tie is the weak class.** Tie recall is 0.297 at an 18% predicted share. The out-of-fold analysis puts tie-F1 at the level of always predicting tie (0.261 vs about 0.264 trivial). both_bad is modestly above trivial (0.228 vs 0.209).
- The "in-sample" validation line printed by cell 171 (macro-F1 0.4415) is not evidence, because validation rows were in the training data. The honest estimates are the out-of-fold CV and the test row above.

**Competition submission:** 26,132 rows, predicted shares model_a 33.7%, model_b 32.9%, tie 19.8%, both_bad 13.7%. These shares, and every row's label, are identical to the lab retrain. The leaderboard score is not known yet; it is likely lower than the notebook test score because of the distribution shift in §5.

---

## 2. Frozen pipeline

Everything below was fixed before the test split or the leaderboard was used (`FROZEN_PIPELINE.json`).

| Component | Choice |
|---|---|
| Data | Fixed 70/15/15 split grouped by prompt (md5), SEED = 42. Final fit on train + validation (78,640 rows), as approved. |
| Features | The notebook's 261 columns minus `user_tokens`, `assistant_tokens_total`, `assistant_token_ratio` = 258 |
| Model | LightGBM multiclass: lr 0.02, extra_trees, min_child_samples 300, reg_lambda 10, 31 leaves, subsample 0.8 (freq 1), colsample 0.8 |
| Trees | Per seed: early stopping (patience 100) on a grouped 15% holdout, then a refit on 100% of rows with round(best_iter ÷ 0.85) trees |
| Seeds | 5; random states 42, 1042, 2042, 3042, 4042 |
| Symmetry | Average of the prediction and the A/B-swapped prediction (labels permuted [1,0,2,3]). Exactly swap-invariant (measured 0.0). |
| Decision | Multiply probabilities by [1, 0.9955, 2.0090, 2.4553] and take the argmax. Weights were tuned on 5-seed out-of-fold predictions over train + validation (grouped 5-fold CV) and not changed afterwards. |

Tree counts (early-stopping best → refit) were identical in the lab and in Colab: 557→655, 649→764, 694→816, 926→1089, 738→868.

**Expected performance from CV (out-of-fold, 78,640 rows):** nested macro-F1 0.3766 [0.3733, 0.3799]; argmax 0.2977; macro-AUC 0.6530; log loss 1.1944.

---

## 3. Why this model was selected

The research phase compared architectures, losses, features and decision rules under one protocol: grouped CV inside train, paired prompt-group bootstrap, a pre-registered adoption bar. The details are in `EXPERIMENT_RESULTS.md`.

| Alternative | Evidence | Outcome |
|---|---|---|
| Class-imbalance fixes (balanced weights, focal, logit adjustment) | Calibrated probabilities plus a tuned decision rule recover the whole 0.29 → 0.37 gap; training-side fixes are equivalent to a shifted boundary (E6, notebook) | Not needed. The decision rule does the job. |
| Hierarchical / ordinal / MoE / invariant-hierarchy models | Tie or lose against a regularized flat GBDT (notebook) | Rejected |
| Specialist tie and both_bad heads (E4) | Heads rank slightly worse than the shared model; stacking coefficients ≈ 0 | Rejected |
| Structured Siamese–Davidson–hurdle model (E5) | Worse alone (log loss +0.0087); blend gain +0.0005 log loss, F1 n.s. | Rejected, complexity not justified. Its ablation is still a finding (§4). |
| Pair-distance, similarity, both-failure features (E3) | Explicit \|d\| features slightly hurt (log loss +0.0006) | Rejected |
| Swap-duplicate augmentation | No gain over TTA alone | Rejected; TTA kept |
| Calibration (E7) | Out-of-fold ECE already 0.005–0.008 | Not needed |
| General 4×4 decision map or share-matching (E6) | Within noise of diagonal weights (+0.0012 [−0.0005, +0.0026]) | Diagonal weights kept (simplest) |
| Notebook's plain booster | Reference | Beaten in out-of-fold by regularized comboA with a full-data refit: log loss −0.0030 [−0.0040, −0.0019], macro-AUC +0.0037 [+0.0022, +0.0050], nested F1 +0.0034 [+0.0005, +0.0063] |
| **Selected: regularized LightGBM + full-data refit + 5 seeds + TTA + diagonal weights** | The only change with a significant, replicated out-of-fold gain; also simplest | Adopted |

Further adoption notes:
- **More data helps** (E1), mostly for both_bad (AUC +0.011 from 50% → 100% of training), so retraining on train + validation is justified.
- **The 3 dropped columns** are the most shifted features in the competition file (E9) and cost nothing in-distribution (log loss +0.0002 [−0.0001, +0.0005]).
- **5 seeds** give a small, reliable variance reduction (log loss −0.0003 [−0.0005, −0.0002]).

---

## 4. Scientific findings from the study

1. **Imbalance is a decision-boundary problem, not a modelling problem.** Argmax gives macro-F1 about 0.30; tuned weights give about 0.37 with the same probabilities.
2. **Tie is not recognizable overall** with these features: out-of-fold tie-F1 sits at the always-predict-tie level. There is a small high-precision region (top 1% of tie scores: precision 0.39, 2.5× the base rate).
3. **both_bad is recognizable only modestly** (AP 1.6–1.7× prevalence; top 1% has about 3× lift).
4. **Ties depend on both closeness of the two responses and prompt context** (E5 ablation: removing either lowers tie AP by about 0.007–0.009, CIs exclude 0).
5. **Labels are noisy.** Majority consistency across repeated prompts is about 0.67, which caps what any model can reach.
6. **Six model families tie or lose against a regularized flat GBDT**; the gains came from regularization and using all rows, not from architecture.

---

## 5. Distribution-shift finding (documented, not corrected)

An adversarial classifier separates train from `test_features.csv` with AUC 0.988. `user_tokens` has a median of about 87 in the competition file vs 25 in training, and is about 3.7× the first prompt's tokens (vs about 1.0×). A plausible reading is longer or multi-turn conversations, but this is a hypothesis, since the table has no turns column. Every feature block is shifted.

Per your decision, **no covariate-shift reweighting, class-proportion estimation or prior-shift correction was applied.** The only shift-related step is dropping the 3 most shifted columns. The decision weights are fairly robust to prior changes (±20% changes in the minority priors move macro-F1 by 0.003 at most), but the leaderboard score may still be below the notebook test score.

---

## 6. Protocol compliance

- All model selection and tuning used training-only grouped CV. Validation was used for confirmation twice (both declared in `EXPERIMENT_RESULTS.md` §11). Decision weights came from out-of-fold predictions.
- Retraining on train + validation happened only after selection was finished, as approved.
- The notebook test split was evaluated through `final_report` (cell 173) in the Colab run. In the executed notebook cells 167–179 have consecutive execution counts 69–75, and the final table holds exactly one row for each baseline and for MY METHOD, so there is no sign of a repeated run since the last kernel restart. I cannot verify beyond that.
- Cell 169 also scored the notebook's baselines on the test split once, as the notebook intends.
- The leaderboard has not been used for any decision. No competition labels were estimated or reconstructed. No model names were used as features.
- The only modification to the notebook is the replacement of the placeholder in cell 171 (verified by diff: no other cell differs).

---

## 7. Limitations

- One data split, one test draw. The F1 margin over the best baseline (+0.0056) is not distinguishable from noise on its own.
- Hyperparameters were chosen among about 10 configurations on the same out-of-fold data, which is mildly optimistic. The three top configurations were within noise of each other.
- Validation was used twice for confirmation.
- The early-stopping point varies a lot across seeds (557–926 on the same holdout), so the loss curve is flat and the tree count is only loosely determined. The averaged 5-seed model reduces the effect, but this is an unmeasured risk.
- Tie is not recognized above the trivial level overall.
- Leaderboard performance under the distribution shift is unknown. The competition labels are hidden.
- The lab and Colab agree on tree counts, and the competition submissions are identical row by row (26,132 of 26,132 labels). Parity was checked on predicted labels, not on raw probabilities, which I did not receive.

---

## 8. Reproducibility

| Item | Value |
|---|---|
| Seeds | split SEED = 42; CV model seeds (42 if s = 0 else 1000·s) + fold; final model random states 42, 1042, 2042, 3042, 4042; early-stopping split `GroupShuffleSplit(random_state=42)` |
| Environment (lab) | Python 3.13.18, LightGBM 4.7.0, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, 2 threads |
| Data hashes | `slim.parquet` 540895ab…; `test_features.csv` a7fbc28e…; train+val matrix (train rows then validation rows) in `FROZEN_PIPELINE.json` |
| Artifacts | `results/final_model/` (5 boosters, metadata, parity predictions), `results/stage1_cv_trainval.json` and OOF caches, `FROZEN_PIPELINE.json`, the executed notebook |
| Re-running | `python stage3_train_final.py data/slim.parquet data/test_features.csv` reproduces the lab model; in the notebook, cell 171 reproduces it from X_train/X_val |

Small numeric differences between machines (thread count, LightGBM version) are possible. In this case the Colab and lab fits agreed in all tree counts.
