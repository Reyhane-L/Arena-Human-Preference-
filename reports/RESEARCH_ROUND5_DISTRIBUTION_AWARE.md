# Distribution-Aware Training and a New Formulation (E18, E19)

**Date:** 2026-12-05. Distribution-aware training was approved today.

**Versions are kept apart throughout:**
- **v1** is the frozen pipeline you ran yourself in Colab; its public leaderboard score is 0.3473.
- **v2** is my post-hoc version, which you uploaded; it scored lower (score not known to me).
- Every experiment here is new; none of its numbers are leaderboard numbers.

**Integrity:** the notebook test split, validation-only choices and the leaderboard were not used. Both designs were written down before any result existed (`results/e18_dat_rule.txt`, `results/e19_appropriateness_rule.txt`).

---

## 1. E18: does training that emphasizes competition-like rows help?

**Independent design (the criterion used for training cannot select its own winner):**
- The competition rows are split into two disjoint random halves.
- One half trains **D_w**, the domain classifier that sets the *training* weights.
- The other half trains **D_e** (different seed and hyperparameters) and **D_e2** (logistic regression), which define the *evaluation* subsets.
- All domain scores are cross-fitted over the same grouped folds as the vote models, so no row's score comes from a model that saw it. They are symmetrized over the A/B swap and use features only.
- The lenses agree without being copies: D_w vs D_e rank correlation 0.91 (top-20% overlap 78%); D_e vs D_e2 0.72.
- **Check:** the uniform arm A0 reproduces the Stage 1 v1 out-of-fold predictions exactly (max difference 0.0).

**Results** (2 seeds, grouped 5-fold CV over 78,640 train+val rows; differences vs A0 with prompt-group bootstrap 95% CI):

| Arm | **PRIMARY**: macro-F1, top 20% by D_e | Top 20% by D_e2 | D_e-weighted macro-F1 | Overall macro-F1 | Log loss, top 20% by D_e |
|---|---|---|---|---|---|
| A0 uniform (= v1 recipe) | 0.3528 | 0.3600 | 0.3570 | 0.3756 | 1.2352 |
| A1 tempered weights √(p/(1−p)) | −0.0015 [−0.0059, +0.0029] | −0.0031 [−0.0071, +0.0013] | −0.0011 | −0.0005 | +0.0016 [+0.0008, +0.0024] |
| A2 full importance weights | **−0.0118 [−0.0167, −0.0062]** | −0.0113 | −0.0098 | −0.0107 | +0.0062 |
| A3 train on the competition-like half only | −0.0030 [−0.0076, +0.0021] | **−0.0053 [−0.0099, −0.0001]** | −0.0043 | −0.0060 | +0.0038 |
| A4 domain score as a feature | −0.0002 [−0.0036, +0.0030] | −0.0005 | −0.0010 | +0.0009 | −0.0005 [−0.0010, −0.0001] |

A distribution-aware decision layer (weights tuned on the competition-like half, by D_w) did not change any conclusion.

**Answer: distribution-aware training does not help under any tested condition, and the stronger the emphasis, the worse.**
- **Full importance weighting is the worst arm.** It lowers macro-F1 by about 0.01 even on the competition-like rows it was meant to serve. Its early stopping triggers after about 165–265 iterations against about 440 for A0: concentrated weights shrink the effective sample size, so the model learns less from everything.
- **Throwing away the less competition-like half (A3)** hurts overall and does not help the target region.
- **Tempered weights (A1)** are neutral within noise.
- **The domain-score feature (A4)** gives a very small, borderline ranking gain in the competition-like region (log loss −0.0005, A-vs-B AUC +0.0007 [+0.0001, +0.0013]). It appeared larger with one seed and shrank with two, and macro-F1 does not move. **By the pre-registered rule, this is not a finding.**
- **By decile** (`results/e18_report.json`): the weighted arms lose most in the easy and middle deciles and gain nothing in the hardest decile. In decile 10 all arms lie between 0.336 and 0.344.

**Why:** this agrees with round 4, from a different direction. The competition-like region lacks **information**, not **training emphasis**. Its learning curve had already plateaued; re-weighting reallocates a fixed amount of information and pays for it with variance.

## 2. E19: a new formulation, "appropriate length and formatting"

**Hypothesis (from round 4):** voters reward the answer whose length and formatting suit the prompt, which would explain why "longer wins" fades in demanding prompts. The table has no notion of what a prompt calls for.

**Method:**
- For 6 response properties (tokens, words, bold, list items, headers, paragraphs), a regressor learns the *expected* value from the prompt and category columns alone. It is nested inside each fold and cross-fitted for training rows.
- New features: the absolute and one-sided deviations of each answer from that expectation, as A−B differences and symmetric summaries. The expectation itself cancels in A−B differences, so only these non-linear terms are new.

**Result: null.**

| E19 vs A0 | Difference [95% CI] |
|---|---|
| Overall macro-F1 | +0.0002 [−0.0016, +0.0018] |
| Overall log loss | −0.0002 [−0.0005, +0.0001] |
| Primary endpoint (top 20%, D_e) | −0.0031 [−0.0069, +0.0012] |

**The mechanism itself is contradicted by a direct check.** If "closer to the expected length wins" were true, the A−B difference in |deviation| would have a *negative* relationship with A winning. In the competition-like region it is *positive* (AUC − 0.5 = +0.05 for tokens): the answer further from the typical length still wins, because those deviations are mostly *longer than expected*. Only for bold and lists, and only in the easy region, is there a faint sign that "appropriate" formatting wins (−0.035 and −0.012).

**So "longer wins" fades in hard battles not because voters start penalizing excess length,** but because something not in the columns (correctness, relevance) dominates.

## 3. What this round establishes, and what it does not

**Established (with this design):**
1. Re-weighting or sub-setting the training data toward competition-like battles does not improve performance there. Full importance weighting harms it.
2. A domain-direction feature learned from the unlabeled competition rows adds at most a borderline ranking signal.
3. "Appropriateness relative to the prompt" is not the missing mechanism.

**Not established; these remain open:**
- **Label or concept shift in later conversation turns.** No labelled later-turn battles exist, so no method here can learn it; only the leaderboard reflects it.
- **v2 vs v1 on the leaderboard.** v2 scored lower than v1. On training rows the lens shows v2 ≥ v1 in 9/10 deciles, but it cannot represent v2's within-file repeat feature on a file with half the repeats. The size of the v1−v2 leaderboard difference would tell whether this is noise (paired SD about 0.002 at 7,840 rows in-distribution) or a real transfer failure of the transductive feature. That is analysis, not selection, and needs v2's score.

## 4. Where the missing information is, and which hypotheses remain worth testing

The three sources of missing information are now measured: content quality in long battles, a per-prompt or per-voter latent, and the later-turn context. Remaining hypotheses, ranked by how directly they target one of these:

| # | Hypothesis | Targets | Status / what it would need |
|---|---|---|---|
| 1 | **Voter history.** In real deployment a user's earlier votes in the same session are known. Our ICC shows the per-prompt/voter latent holds 23–32% of the remaining tie/both_bad variance. | Voter latent | **Not testable without crossing a line.** Training holds first turns and the competition holds later turns, possibly of the *same* sessions. Inferring session links between the two files would use training labels as identity-linked features for competition rows. That is leakage exploitation in this competition, though legitimate in a production system. I recommend asking the instructor rather than doing it. |
| 2 | **Semi-supervised adaptation** (self-training or consistency on the unlabeled competition half C_w; evaluated with D_e) | Later-turn feature regime | Allowed under today's approval and testable with the E18 design. My prior: small, because it adds no label information. A4, the cheapest semi-supervised signal, was borderline. |
| 3 | **Ideal-point utility model** (each answer's utility falls with distance from a prompt-specific ideal learned from votes) | Content proxy via structure | E19 tested the unsupervised version and contradicted the mechanism, so its prior is now low. |
| 4 | **Bonus A oracle:** how much would true model identity add? | Upper bound of "who wrote it" | Needs the model-name file. It quantifies one more missing-information source exactly. |
| 5 | **Text-based content features** (outside the project rules) | Content quality | The only route to the dominant missing information; research-only, with a judge not trained on Arena votes. |

## Files

| File | Content |
|---|---|
| `e18_domain.py` | Independent, cross-fitted domain scores (`results/e18_domain.npz`) |
| `e18_dat.py` | Arms A0–A4 (`results/oof_e18_*`) |
| `e18_report.py` | All endpoints (`results/e18_report.json`) |
| `e19_appropriate.py` | E19 (`results/oof_e19_*`, `results/e19_features.parquet`) |
