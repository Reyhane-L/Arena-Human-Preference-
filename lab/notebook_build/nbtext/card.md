<div dir="ltr" style="text-align: left">

## 7.5 Contribution card / کارت مشارکت

**Idea title / عنوان ایده:** A regularized, exactly swap-symmetric boosted ranker with a frozen out-of-fold decision rule, plus evidence on why `tie` and `both_bad` stay hard.

**Problem / مسئله:** With argmax, the Section 7.2 booster almost never predicts `tie` or `both_bad` (test recall 0.038 and 0.027; macro-F1 0.3024). Tuned decision weights lift macro-F1 to 0.3691, so the open weakness is ranking quality. The hardest sub-decision is "is there a winner at all?" (AUC 0.59–0.60, against 0.71 for A vs B).

**Hypothesis / فرضیه:**
1. Imbalance is a decision-boundary problem: a calibrated model plus tuned class weights fixes it, and training-side fixes add nothing.
2. Ranking quality is limited by variance and missing information, not by model form. So regularization, using all rows and seed averaging should help; new architectures should not.

**Method / روش:**
- **Features:** the 261 table features minus `user_tokens`, `assistant_tokens_total` and `assistant_token_ratio` (the most shifted in the competition file), leaving 258.
- **Model:** LightGBM multiclass (lr 0.02, extra_trees, min_child_samples 300, reg_lambda 10, 31 leaves, subsample/colsample 0.8).
- **Tree count:** per seed, grouped 15% early stopping, then a refit on all of train+val with best_iter / 0.85 trees.
- **Ensemble and symmetry:** 5 seeds (random states 42, 1042, 2042, 3042, 4042); A/B test-time averaging, which makes the model exactly swap-invariant.
- **Decision rule:** multiply probabilities by [1, 0.9955, 2.009, 2.4553], then argmax. The weights come from 5-seed out-of-fold predictions of grouped 5-fold CV and were never re-tuned.
- **Selection protocol:** all choices were made on training-only grouped CV with a paired prompt-group bootstrap. Code: cell 171, `final_pipeline.py`, `FROZEN_PIPELINE.json`.

**Results / نتایج:**
- **Test split, one evaluation (7.3):** macro-F1 0.3747, macro-AUC 0.6546, tie recall 0.297, both_bad recall 0.246, invariance 0.0. The best baseline scored 0.3691 / 0.6483.
- **Margins:** the macro-F1 margin (+0.0056) is within single-split noise (validation 95% interval about ±0.009). The macro-AUC margin (+0.0063) matches the out-of-fold gain.
- **CV estimate on train+val:** 0.3766 [0.3733, 0.3799].
- **Submission:** the Colab and lab submissions are identical row by row.
- **Leaderboard (public, v1 = this method as run in Colab):** best macro-F1 **0.3473** (4th; first place 0.3508) after ___ submissions (number of submissions to fill in; never used for a decision). The 0.0035 gap to first place is below one sampling SD of the public part (0.0058). The v2 variant (7.4b) was also uploaded and scored lower than v1; its score is not recorded here and is not attributed to v1.

**Ablation / ablation** (out-of-fold, paired bootstrap):

| Component | Effect |
|---|---|
| Decision weights vs argmax | macro-F1 0.2977 → 0.3766 |
| Regularization + full-data refit vs notebook booster | log loss −0.0030 [−0.0040, −0.0019]; macro-AUC +0.0037 [+0.0022, +0.0050]; F1 +0.0034 [+0.0005, +0.0063] |
| 5 seeds vs 1 | log loss −0.0003 [−0.0005, −0.0002] |
| Dropping 3 shifted columns | log loss +0.0002 [−0.0001, +0.0005] (no in-distribution cost) |

**What did not work / چیزهایی که کار نکردند:**
- **Losses and resampling:** 7 imbalance losses and 7 symmetric resampling schemes (Section 4). Each either does nothing or only shifts the boundary; none beats the free post-hoc rule, and none improves macro-AUC.
- **Model structure:** ordinal and two-stage models (Section 2, ordinal macro-AUC −0.0059 [−0.0101, −0.0021]); invariant-by-construction models (Section 3; −0.004 to −0.013 vs TTA); per-cluster rules, cluster features and a soft mixture of experts (Section 6, MoE −0.031 macro-AUC).
- **Added features:** pair-distance and both-failure features; specialist tie/both_bad heads.
- **Label-noise handling:** soft labels built from the other votes on the same prompt (F1 −0.0003 [−0.0020, +0.0016]).
- **Distribution-aware training and adaptation (7.6, post-hoc, independent evaluation lenses):** importance weights (full weights −0.0118 [−0.0167, −0.0062] on competition-like rows), training on the competition-like half only, a domain-score feature, "appropriate length" features (+0.0002 overall), self-training and shift-feature pruning with unlabeled competition features (primary endpoint −0.0017 to −0.0021, all CIs contain 0). Smoothing predictions across rows with the same prompt fingerprint: +0.0002 [−0.0003, +0.0006].

**Why `tie` / `both_bad` stay hard (diagnostics):**
- **Shared per-prompt component:** after the model, 23% of the remaining tie variance and 32% of the remaining both_bad variance is shared within a prompt (ICC). The features do not see this per-prompt or per-voter component.
- **Confident flags are weak:** the top 1% of scores reach only 0.41 (tie) and 0.38 (both_bad) precision. They are calibrated, so useful for triage, but too weak for automatic decisions.
- **Why the leaderboard is lower than CV (7.6.1):** v1's out-of-fold macro-F1 falls from 0.385–0.398 in the least competition-like deciles to 0.344 in the most competition-like one (−0.050 [−0.062, −0.037]), close to the 0.347 on the public leaderboard. The loss is in ranking (A-vs-B AUC 0.743 → 0.672), not in the decision boundary (re-tuned weights: 0.3421 vs 0.3442), and the learning curve of that region plateaus at half the data.
- **The per-prompt component is real but not in the features (7.6.3):** inside train+val, adding the other battles' votes on the same prompt raises macro-F1 by +0.092 [+0.077, +0.107] (both_bad F1 0.33 → 0.51), while smoothing the model's own predictions across those battles adds nothing. The vote-based link was not used: it would breach the grouped-split protocol, and only about 5% of competition rows could be linked (expected gain about +0.002).
- **No LLM needed for the `cat_*` tags:** predicted tags cost only 0.003 macro-AUC versus the real LLM-made tags (Bonus B).

**Limitations / محدودیت‌ها:**
- One split and one test draw; noisy labels (repeated-prompt majority consistency 0.67).
- About 10 configurations were compared on the same out-of-fold data, and validation was used three times (all declared).
- The early-stopping point varies across seeds (557–926 trees).
- `tie` F1 is at the trivial level overall.
- The leaderboard is a noisy and different-population check: sampling SD 0.0058 on its public part, and a mismatch with training that the 7.6 experiments could not repair.
- The competition file differs strongly from training (adversarial AUC 0.988). 90% of its rows have `user_tokens` above 1.5× the prompt's tokens (training: 19.5%), which points to later turns of conversations; training keeps only first turns. This was documented, not corrected.

**Post-hoc extension (after the test evaluation; CV evidence only):** v2 adds one label-free feature, the number of other battles in the same file with the same prompt fingerprint (7.4b). It raises both_bad AP by +0.008 and nested macro-F1 by +0.0035 [+0.0017, +0.0054] in grouped CV, and passed the pre-registered bar. The validation check agreed on ranking metrics but not on macro-F1 (−0.003, n.s.).

**Next step / قدم بعدی:**
- **Answer the open measurement:** how much does model identity add (Bonus A oracle experiment, needs the model-name columns)? It bounds the part of the missing information that is "who wrote the answer".
- **Within the rules:** model the per-prompt component directly, e.g. a hierarchical model with a prompt-level random effect estimated from the repeated prompts in each file. Also, if later-turn battles ever become available as labelled training data, add a conversation-depth feature.
- **Outside this project's rules (research only):** semantic features of prompt and responses, which are the only route to "equally good" vs "equally bad", but only with a judge model that was not trained on Arena votes.

</div>
