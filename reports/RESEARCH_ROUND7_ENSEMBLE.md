# Research round 7: heterogeneous ensemble and stacking (E24)

**Date:** 2026-12-05. Pre-registered in `results/e24_ensemble_rule.txt` before any result. The notebook test split and the leaderboard were not used. No competition labels were sought.

**Versions:**
- **v1** = your frozen method (leaderboard 0.3473).
- **v2** = v1 + repeated-prompt count (uploaded, scored lower).
- A **v3** would be a post-hoc candidate with CV evidence only.

## The assumption tested

Earlier rounds showed that no *single* model family beats the regularized LightGBM. What remained untested was whether models with a different inductive bias, trained on the *same* features, make errors that are uncorrelated enough to improve an ensemble.

## Design

| Item | Setup |
|---|---|
| Features | v2 feature set (259 columns) |
| CV | Same grouped 5 folds; A/B test-time averaging for every model |
| Member 1 | XGBoost: depth 6, η 0.03, λ 10; grouped early stopping, then refit; 2 seeds |
| Member 2 | MLP: 2×256, dropout 0.3; trained with swapped copies of every row; early stopping; 3 seeds |
| Combiner C1 | Log-linear blend with v2 (5 seeds), weights chosen nested by log loss |
| Combiner C2 | Logistic stacker on log-probabilities plus 4 symmetric context features, nested |
| Decision weights | Nested for every model |
| Uncertainty | Prompt-group bootstrap, B = 500 |

## Results (78,640 train+val rows, held-out grouped CV)

| | Nested macro-F1 | Log loss | Macro-AUC | tie F1 | both_bad F1 | both_bad AP | F1, top 20% by D_e |
|---|---|---|---|---|---|---|---|
| v1 | 0.3766 | 1.1944 | 0.6530 | 0.261 | 0.228 | 0.196 | 0.352 |
| v2 | 0.3801 | 1.1926 | 0.6552 | 0.264 | 0.236 | 0.204 | 0.357 |
| XGBoost alone | 0.3800 | 1.1928 | 0.6543 | 0.255 | 0.241 | 0.207 | 0.360 |
| MLP alone | 0.3771 | 1.1961 | 0.6518 | 0.251 | 0.229 | 0.203 | 0.358 |
| **C1 blend** | **0.3820** | **1.1912** | **0.6567** | 0.265 | 0.243 | 0.210 | 0.360 |
| C2 stacker | 0.3818 | 1.1912 | 0.6561 | 0.267 | 0.242 | 0.209 | 0.359 |

The C1 blend weights were stable across folds: v2 0.3, XGBoost 0.4–0.5, MLP 0.2–0.3.

**C1 vs v2 (95% CI):**

| Metric | Difference |
|---|---|
| **PRIMARY:** nested macro-F1 | **+0.0019 [−0.0000, +0.0040]** |
| Log loss | −0.0014 [−0.0018, −0.0010] |
| Macro-AUC | +0.0014 [+0.0009, +0.0019] |
| tie AP | +0.0024 [+0.0012, +0.0034] |
| both_bad AP | +0.0059 [+0.0038, +0.0076] |
| both_bad F1 | +0.0065 [+0.0020, +0.0111] |
| Top 20% by D_e | +0.0029 [−0.0012, +0.0072] |
| Top 20% by D_e2 | +0.0015 [−0.0024, +0.0056] |

C2 vs v2 on the primary endpoint: +0.0016 [−0.0002, +0.0038].

## Verdict

**By the pre-registered rule, no combiner qualifies.** The primary CI for C1 reaches exactly 0. An interim look with fewer seeds had shown +0.0025 [+0.0004, +0.0044]; I report the full, pre-registered result.

**What is genuine:** the ensemble improves probability quality significantly on every ranking metric. This includes AP for both minority classes, and no competition-like subset is harmed. It is the first change since v2 that improves both_bad and tie ranking together. Most of the gain is variance reduction. The members' errors are highly correlated (residual correlation 0.996–0.999), so a larger *diverse* ensemble has limited headroom.

**What is not established:** a macro-F1 gain over v2. Even if real, its size (about +0.002) is below the leaderboard's sampling SD (0.0058). Against **v1**, C1 is +0.0054 [+0.0033, +0.0074], but about two-thirds of that comes from v2's feature, not from the ensemble.

## Your decision

I have not built a v3 submission, because the claim rule was not met. The competition-file refits are ready (`results/comp_e24_*`), so a blend submission takes a few minutes if you choose it anyway. The argument for it: better ranking metrics, and no measured harm in any region. The argument against: the pre-registered primary did not pass, and v2 (the base of this blend) did worse than v1 on the public leaderboard.

## Files

- **Scripts:** `e24_members.py`, `e24_report.py`
- **Results:** `results/e24_report.json`, `results/oof_e24_*`, `results/comp_e24_*`
- **Rule:** `results/e24_ensemble_rule.txt`
