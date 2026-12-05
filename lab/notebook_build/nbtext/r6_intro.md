<div dir="ltr" style="text-align: left">

## 7.6 Extended research after the competition submission (rounds 4–6)

**Status and integrity.** Everything in 7.6 was done *after* the single test evaluation (cell 173) and after the frozen method was submitted. The notebook test split is **not** used here (**do not re-run cells 169 or 173**), the leaderboard was not used for any decision, and no competition label was found, estimated or reconstructed. Every experiment was written down (`results/*_rule.txt`) before its first result existed. The numbers below were produced by the lab scripts listed at the end (same features, same grouped split, `SEED = 42`); the tables are **recorded results, not recomputed by the cells of this notebook**, except cell 7.6.3, which runs here.

**Two versions, kept apart.**
- **v1** is the frozen method of cell 171, the one you ran yourself in Colab. Its best public leaderboard score is **0.3473** (4th place; first place 0.3508).
- **v2** is the post-hoc variant of 7.4b (v1 + the repeated-prompt count). It was also uploaded and scored lower than v1 (its exact score was not available to the analysis).
- Every number below is for v1 unless a row says v2.

### 7.6.1 Why the leaderboard is lower than cross-validation (E17: diagnostics only, no model changed)

**The gap to first place is noise.** On a public part of about 7,840 rows, the sampling SD of one model's macro-F1 is **0.0058**. For two close variants of the same model (v1 vs v2) it is 0.0023, and for two teams' models about 0.004–0.007. The gap of 0.0035 is below one SD, so the public leaderboard cannot say whether v1 is worse than the top three.

**The real gap is CV → leaderboard (0.377 → 0.347), and it follows where the competition rows lie.** An adversarial LightGBM (features only, cross-fitted, AUC 0.863) gives every training row a "looks like a competition row" score. Scoring the out-of-fold v1 predictions by decile of that score:

| Decile (10 = most competition-like) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 macro-F1 | 0.385 | 0.398 | 0.392 | 0.378 | 0.381 | 0.368 | 0.376 | 0.367 | 0.359 | **0.344** |
| A-vs-B AUC (decisive rows) | 0.743 | 0.726 | 0.724 | 0.722 | 0.716 | 0.693 | 0.698 | 0.684 | 0.681 | 0.672 |
| tie-vs-both_bad AUC | 0.690 | 0.714 | 0.702 | 0.670 | 0.676 | 0.676 | 0.674 | 0.658 | 0.662 | 0.629 |
| median shorter-answer tokens | 286 | 292 | 318 | 346 | 363 | 396 | 443 | 484 | 543 | 604 |

- Decile 10 minus deciles 1–3 is **−0.050 [−0.062, −0.037]** (prompt-group bootstrap). A second adversarial model with other seeds reproduces the trend (Spearman −0.86). 65% of competition rows lie beyond the training rows' top-decile cutoff.
- **The loss is in ranking, not in the decision boundary.** Weights re-tuned inside decile 10 give 0.3421, against 0.3442 for the global weights. Every sub-task AUC falls. The learning curve of decile 10 plateaus at half the training data.
- **Signals collapse together.** For decisive rows the strength |AUC − 0.5| of the A−B length difference keeps 69% of its value in the hard region; bold keeps 44% and list items 39%. When both answers are long, formatted and respond to a demanding prompt, "longer or more formatted wins" stops discriminating, and the vote depends on content that these columns do not measure.

### 7.6.2 Does emphasizing competition-like training rows help? (E18, E19: both null)

**E18 design (the criterion used for training cannot select its own winner).** The competition rows (features only) are split into two disjoint random halves. One half trains the domain classifier D_w that sets *training* weights; the other half trains the *evaluation* lenses D_e (LightGBM) and D_e2 (logistic regression). All domain scores are cross-fitted over the same grouped folds. The uniform arm A0 reproduces the v1 out-of-fold predictions exactly. Two seeds; differences vs A0 with prompt-group bootstrap 95% CI. **Primary endpoint:** macro-F1 on the 20% most competition-like held-out rows by D_e (A0 = 0.3528).

| Arm | Primary: top 20% by D_e | Top 20% by D_e2 | Overall macro-F1 |
|---|---|---|---|
| A1 tempered importance weights | −0.0015 [−0.0059, +0.0029] | −0.0031 | −0.0005 |
| A2 full importance weights | **−0.0118 [−0.0167, −0.0062]** | −0.0113 | −0.0107 |
| A3 competition-like half only | −0.0030 [−0.0076, +0.0021] | **−0.0053 [−0.0099, −0.0001]** | −0.0060 |
| A4 domain score as a feature | −0.0002 [−0.0036, +0.0030] | −0.0005 | +0.0009 |

No arm helps, and the stronger the emphasis the worse the result. Full weighting shrinks the effective sample (early stopping after about 165–265 trees against about 440). A4 shows a borderline ranking gain in the hard region (log loss −0.0005 [−0.0010, −0.0001]) that does not reach macro-F1, so by the pre-registered rule it is not a finding.

**E19: "appropriate length and formatting".** Hypothesis: voters reward the answer whose length and formatting suit the prompt. Features: deviations of each answer from a prompt-conditional expectation (cross-fitted, nested). Result: overall macro-F1 **+0.0002 [−0.0016, +0.0018]**, primary endpoint −0.0031 [−0.0069, +0.0012]. A direct check contradicts the mechanism: in the competition-like region the answer *further* from the typical length still tends to win (AUC − 0.5 = +0.05 for tokens). Length stops mattering not because excess is penalized, but because something not in the table dominates.

</div>
