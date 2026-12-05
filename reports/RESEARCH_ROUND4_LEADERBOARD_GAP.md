# Why the Leaderboard Is Lower, and What That Says About the Project (E17)

**Date:** 2026-12-05. **Status:** diagnostics only. No model was trained or changed, the notebook test split was not used, and the leaderboard was not used for any decision.

The competition file was used label-free, through the "comp-similarity lens" approved in round 2 for reporting only. As agreed earlier, class proportions of competition-like rows are not reported: that would amount to estimating the competition's class mix.

**Context:** your best public leaderboard score is 0.3473 (4th), from **v1**, the frozen pipeline you ran yourself in Colab (`submission.csv`). **v2**, my post-hoc version (`submission_v2.csv`), was also uploaded and scored lower (exact score not known to me). First place is 0.3508. The same pipeline scores 0.3766 in grouped CV and 0.3747 on the notebook test split.

---

## 1. The gap to first place is noise

On a public leaderboard of about 7,840 rows (30% of 26,132), the sampling noise of macro-F1, estimated by redrawing rows from the out-of-fold predictions, is:

| Quantity | SD at 7,840 rows |
|---|---|
| One model's macro-F1 | 0.0058 |
| Difference between two close variants of the same model (v1 vs v2; 4.6% of labels differ) | 0.0023 |
| Difference between two teams' models (less correlated; plausible range) | about 0.004–0.007 |

The gap to first place (0.0035) is below one SD. **The leaderboard cannot say whether your model is worse than the top three.** The final ranking on the private 70% may reorder them.

Caveat: rows were drawn without their prompt groups, which slightly underestimates the noise. (Correction, 2026-12-05: the 0.3473 is v1's score; see §5.)

## 2. The real gap is CV → leaderboard (0.377 → 0.347), and it is explained by where the competition rows live

**Method:** an adversarial LightGBM classifier separates train + val rows from competition rows (features only, 258 columns, cross-fitted; AUC 0.863). Each training row gets an out-of-fold score for how competition-like it looks. The out-of-fold predictions of the final model are then scored by decile of that score, with the frozen weights.

| Decile (1 = least, 10 = most competition-like) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 macro-F1 | 0.385 | 0.398 | 0.392 | 0.378 | 0.381 | 0.368 | 0.376 | 0.367 | 0.359 | **0.344** |
| v2 macro-F1 | 0.389 | 0.401 | 0.395 | 0.381 | 0.385 | 0.374 | 0.380 | 0.367 | 0.363 | 0.350 |
| A-vs-B AUC (decisive rows) | 0.743 | 0.726 | 0.724 | 0.722 | 0.716 | 0.693 | 0.698 | 0.684 | 0.681 | 0.672 |
| no-winner AUC | 0.606 | 0.628 | 0.605 | 0.598 | 0.603 | 0.591 | 0.598 | 0.596 | 0.587 | 0.580 |
| tie-vs-both_bad AUC | 0.690 | 0.714 | 0.702 | 0.670 | 0.676 | 0.676 | 0.674 | 0.658 | 0.662 | 0.629 |
| length alone, A-vs-B AUC | 0.710 | 0.685 | 0.692 | 0.690 | 0.686 | 0.659 | 0.670 | 0.642 | 0.642 | 0.621 |
| median shorter-response tokens | 286 | 292 | 318 | 346 | 363 | 396 | 443 | 484 | 543 | 604 |
| median `cat_if_score` | 0 | 1 | 1 | 1 | 1 | 2 | 2 | 2 | 2 | 3 |

- **The decline is real and robust.** Decile 10 minus deciles 1–3 is −0.050 [−0.062, −0.037] (prompt-group bootstrap). A second adversarial model with a different seed and feature subsample reproduces it: the scores correlate 0.94, the decile trend has Spearman −0.86, and decile 10 is again 0.344.
- **The most competition-like decile scores 0.344, close to the leaderboard's 0.347.**
  - 65% of competition rows are scored as more competition-like than the training rows' top-decile cutoff, so most leaderboard rows lie beyond the training data, and the training data can't show how the model behaves there.
  - The agreement is suggestive, not a prediction: no importance-weighted estimate was made, because it would require estimating the competition's class mix.
- **What the competition-like region looks like:** long answers on both sides (the shorter answer has a median of 604 tokens, against 286), instruction-heavy prompts (median `cat_if_score` 3, against 0), and, per round 3, earlier conversation turns. The strongest shift features are `cat_if_score`, `prompt_token_count`, `cat_if` and the bold/token minima.

## 3. The model loses information there, not calibration

| Diagnostic in decile 10 | macro-F1 |
|---|---|
| Frozen global weights | 0.3442 |
| Weights re-tuned inside decile 10 (nested over prompts) | 0.3421 |
| argmax | 0.2800 |

- **A better decision boundary does not help.** Re-tuning the weights for the competition-like region is no better than the global weights. The loss is in **ranking quality**: every sub-task AUC falls (A vs B 0.743 → 0.672, tie vs both_bad 0.690 → 0.629).
  - This was a diagnostic only; it is not a correction and nothing was adopted.
- **More data of the same kind does not help.** In the cached learning-curve runs (E1), decile 10's A-vs-B AUC is 0.648 at 12.5% of the training data, 0.665 at 50% and 0.665 at 100%; its macro-F1 plateaus at about 0.333. The easy region keeps improving slightly.
- **Signals collapse together.** For decisive rows, the predictive strength (|AUC − 0.5|) of every major A−B feature shrinks in the competition-like region:

| Feature | Easy region (deciles 1–3) | Hard region (8–10) | Retained |
|---|---|---|---|
| `d_ds_tokens` (length) | 0.196 | 0.135 | 69% |
| `d_sentence_count` | 0.189 | 0.105 | 56% |
| `d_paragraph_length_std` | 0.147 | 0.069 | 47% |
| `d_ds_bold` | 0.177 | 0.079 | 44% |
| `d_list_item_count` | 0.168 | 0.066 | 39% |
| `d_table_count` | 0.046 | 0.059 | 128% |
| `d_ds_header_h2` | 0.016 | 0.031 | 197% |

  Only rare structural cues (tables, h2 headers, emoji) keep or gain strength, and they are weak.
- **Interpretation:** when both answers are long, formatted and respond to a demanding prompt, "longer / more formatted wins" stops discriminating. The vote then depends on content (correctness, relevance, following the instruction) that these columns don't measure. The competition population sits mostly in that regime.

## 4. Answering your questions directly

**Why does the model perform worse than others?**
- There is no evidence that it does: the 0.0035 gap is below the leaderboard's noise.
- **Why it performs worse than its own CV:** the leaderboard rows sit where these features carry the least information (long answers, instruction-heavy prompts, later conversation turns). The same pipeline loses 0.05 macro-F1 on the most competition-like training rows, so a leaderboard score near 0.35 is what this information content supports. Very likely every participant faces the same ceiling, which would explain why the top scores are so close together.

**Fundamental limitations of the approach** (all measured):
1. **Information.** Surface features stop discriminating when both answers are long. The hardest sub-decision, "is there a winner", has AUC 0.58–0.63 everywhere.
2. **A latent per-prompt (and probably per-voter) component.** It holds 23% of the remaining tie variance and 32% for both_bad (E11), and nothing in a single row predicts it (E14).
3. **Label noise.** Majority consistency on repeated prompts is only 0.67.
4. **Population mismatch.** Training contains only first turns; most competition rows lie beyond the training support (65% above the top-decile cutoff), so their behaviour can only be extrapolated.

**What was not investigated before this round, and is now:**
- how leaderboard noise compares with the gap;
- where the CV-to-leaderboard loss comes from (region, class and sub-task);
- whether the loss is in the boundary or in the ranking;
- whether more data would fix it;
- which signals survive.

**Still not investigated, and why:**
- **Training that emphasizes competition-like rows** (covariate-shift weighting). You ruled this out. The evidence also predicts little gain: re-tuned weights did not help and the learning curve has plateaued.
- **The competition's class mix.** Ruled out; also, at an adversarial AUC of 0.86–0.99 it could not be estimated reliably.
- **Text-based features.** Forbidden by the project rules, and the competition file has no text. This is the only route that could address the information limit.

## 5. A stronger research project

The strongest contribution is no longer "a slightly better classifier". It is a **measured explanation of where and why surface-feature preference prediction fails**:

1. **A difficulty map.** Performance falls steadily as battles become long, instruction-heavy and later-turn; within the rules this is close to a ceiling, not a modelling failure (§2–3).
2. **A decomposition of the failure.** The failure is information (ranking AUC, signal collapse, plateaued learning curve), not calibration or decision thresholds.
3. **A structure of the noise.** A per-prompt latent effect and repeated-prompt inconsistency bound what any model of these columns can reach.
4. **Honest leaderboard statistics.** The ranks at the top are within noise.

**Suggested additions to the notebook:** a short section "Why the leaderboard is lower" with the decile table, the boundary diagnostic, the learning curve by region and the signal table. The analyses are label-free on the competition side and use only train + val labels. Each needs a few minutes.

**Decisions only you can make:**
- whether training that emphasizes competition-like rows (forbidden so far) should be tested as a research question. If so, the evaluation must be nested so that the lens never selects its own model;
- _(answered 2026-12-05)_ 0.3473 is **v1**. v2 scored lower on the leaderboard even though, on training rows, the lens puts v2 at least level with v1 in 9 of 10 deciles. The lens cannot see v2's main difference: v2's repeat count is computed inside whatever file is predicted, and the competition file has about half the training share of repeated prompts. Most of v2's 1,320 changed competition labels are on singletons, where its gain in CV was about zero.

## Files

| File | Content |
|---|---|
| `e17_noise.py` | Leaderboard noise; `results/e17_noise.json` |
| `e17_shift.py` | Comp-similarity lens; `results/e17_shift.json`, `results/e17_pcomp.npz` |
| `e17_diag.py` | Sub-task AUCs per decile and the boundary diagnostic; `results/e17_diag.json` |
| `results/e17_learning_by_region.json` | Learning curve by region |
| `results/e17_signal_by_region.csv` | Signal strength by region |
