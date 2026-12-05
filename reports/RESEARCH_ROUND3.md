# Research Round 3: semantics, multi-turn shift, label noise, triage (E14–E16)

**Date:** 2026-12-04. **Baseline:** v2, the frozen v1 recipe plus the repeated-prompt count. Training-only comparisons use the same grouped 5-fold CV and model seeds as E10. Triage uses the existing 5-seed train + validation out-of-fold predictions.

**Integrity:** the notebook test split was not used. Validation was not used for any choice. The competition file was used only label-free. No new feature, model or decision rule was adopted, so the notebook and the submissions are unchanged.

## Summary

| Idea | What was done | Outcome | Kind |
|---|---|---|---|
| 1. Embeddings / judge model | Rules and feasibility check | **Not run: outside the project rules**, and the competition file has no text | Constraint |
| 2. Multi-turn shift | Label-free tests on token-count columns (E15) | Competition rows carry a large amount of **extra user text in every prompt-length bin**; consistent with later-turn battles, but not provable from the columns | Exploratory finding |
| 3. Label noise via soft labels | Prompt-level soft targets vs a generic-smoothing control (E14) | **Null.** No metric moves vs v2; fails the adoption bar | Negative result |
| 4. High-confidence triage | Precision at top-k with bootstrap CIs, per-fold stability, profiles (E16) | Top 1%: tie **0.41**, both_bad **0.38**, both calibrated; v2 improves both_bad flags at top 5–10% | Exploratory finding (useful, but no macro-F1 gain) |

**No genuine improvement to the competition model came out of this round.** The main value is explanatory. Tie and both_bad depend largely on a shared per-prompt factor that the columns don't measure (the E11 ICC). Pooling labels within prompts during training doesn't recover it (E14). The confident minority predictions are enriched about 3×, but they are still wrong more often than right (E16).

---

## 1. Semantic information (embeddings, judge model): not run

- **The rules forbid it.** The project description says the task is to predict the vote from the structural and linguistic features only, without reading the text and without help from a large language model. Rule 3 says to use only the table's features: the prompt text is read once to build the group id and then set aside.
- **It cannot reach the leaderboard.** The competition file contains no text columns, only the 158 feature columns plus `row_id`, so text-based features could not be computed for any competition row.
- **Contamination risk.** Many public reward and judge models were trained on Chatbot-Arena preference data. A judge could therefore have seen these exact battles and their votes, which would make any measured gain partly leakage.
- **Not reachable here.** The workspace cannot reach HuggingFace.

If the instructor explicitly allowed it, the only valid use would be a research-only upper bound on the notebook split: train-only grouped CV, with a judge known not to have been trained on LMArena data. It could never be part of the submitted model.

## 2. Is the competition shift multi-turn? (E15, label-free)

**What the documentation says.** The dataset card defines `turns`, `is_multi_turn`, `evaluation_order` and the context-token columns. It confirms that only `evaluation_order == 1`, single-turn battles were kept. Those columns were constant in training, were dropped, and are absent from the competition file.

| | Train + val | Competition |
|---|---|---|
| `user_tokens` / prompt tokens: 10th / 50th / 90th percentile | 0.74 / 1.00 / 1.83 | **1.50 / 3.65 / 18.4** |
| Rows above training's 99th percentile of that ratio | 1% (by definition) | **45%** |
| `dataset_a_tokens` / `a_token_count`: 10th / 50th / 90th percentile | 0.76 / 1.04 / 1.72 | 0.79 / 1.16 / 2.45 |
| Rows above training's 99th percentile of that ratio (A side) | 1% | 5.3% |
| Median prompt tokens | 23 | 20 |
| Median response-A tokens (`a_token_count`) | 574 | 720 |

**Extra user tokens beyond the prompt (`user_tokens − prompt_token_count`), median, by prompt length:**

| Prompt tokens | ≤5 | 6–10 | 11–20 | 21–40 | 41–80 | 81–160 | >160 |
|---|---|---|---|---|---|---|---|
| Train + val | 1 | 1 | 0 | −1 | −2 | −3 | 8 |
| Competition | **26** | **31** | **40** | **64** | **107** | **185** | **468** |

**How to read this**
- **Competition rows carry substantial user text that the prompt does not contain,** in every prompt-length bin. So this is not an artifact of dividing by short prompts. The excess grows with prompt length, as earlier turns from the same user would.
- **The assistant side is only mildly inflated** (median 1.16 vs 1.04), and the A and B sides move together. The source has separate context-token columns, so `dataset_a_tokens` most likely counts only the current response, while `user_tokens` counts all user turns. This is consistent with the later-turn hypothesis, but it is an inference about column definitions the card doesn't state.
- **Conclusion: strong circumstantial evidence** that the competition rows are battles with earlier conversation context, i.e. later evaluations. **Not proof**, because the defining column is absent.
- **A planned test failed to discriminate.** I expected the user-side and assistant-side ratios to correlate more in the competition file. They are already correlated in training (Spearman 0.70; 0.85 between A and B), probably because tokenizer differences track language, so that test cannot separate the hypotheses.

**Consequences**
- **The model has never seen the target regime.** No training row has conversation context, so there is no labelled data to learn how context changes tie and both_bad votes. Any adaptation would need either those labels, which are forbidden, or the covariate correction you ruled out.
- **The two documented steps are the right ones:** drop the most context-sensitive columns (`user_tokens` and two others, done in v1) and document the shift.
- **v2's predictions barely react to conversation depth:** mean P(tie) is 0.15–0.16 and mean P(both_bad) 0.11–0.12 across the ratio bins. Whether the true rates differ in later turns is unknown.

## 3. Label noise via soft labels (E14): null

**Design (rule written in advance, `results/e14_soft_labels_rule.txt`).**
- **Which rows:** training-fold rows whose prompt was voted on two or more times, about 10.4% of each training fold.
- **SL_group:** target = 0.7 × own vote + 0.3 × the vote distribution of the other battles on the same prompt.
- **SL_prior (control):** the same rows and the same amount of smoothing, with the class prior in place of the other battles' votes.
- **Fixed:** α = 0.3, chosen in advance, no other values tried.
- **Scoring:** held-out rows were always scored against their real labels, paired against the cached v2 out-of-fold predictions (same folds and seeds).
- **Group ids:** `prompt_group` was used only to build training targets, never as a feature.

| Out-of-fold, TRAIN, 2 seeds | Log loss | Tie AP | both_bad AP | No-winner AUC | Nested macro-F1 |
|---|---|---|---|---|---|
| v2 baseline | 1.1952 | 0.2311 | 0.2006 | 0.6021 | 0.3767 |
| SL_group | 1.1954 | 0.2313 | 0.2011 | 0.6022 | 0.3765 |
| SL_prior | 1.1957 | 0.2307 | 0.1995 | 0.6017 | 0.3765 |
| SL_group − baseline | +0.0001 [−0.0001, +0.0004] | +0.0002 [−0.0005, +0.0009] | +0.0005 [−0.0007, +0.0017] | +0.0001 [−0.0005, +0.0008] | −0.0003 [−0.0020, +0.0016] |
| SL_group − SL_prior | −0.0004 [−0.0007, −0.0000] | +0.0006 [−0.0002, +0.0015] | +0.0016 [−0.0001, +0.0035] | +0.0004 [−0.0004, +0.0011] | +0.0000 [−0.0018, +0.0017] |

**Verdict: neither arm passes the adoption bar, so no improvement.**
- SL_group is marginally better than generic smoothing in log loss: the interval reaches 0, and both_bad AP is borderline. So the prompt's other votes carry *some* information as targets. But the result is no better than simply training on the hard labels.
- **Interpretation:** the shared per-prompt component (E11: 23% of the remaining tie variance, 32% for both_bad) is not predictable from the features. Telling the model about it through the targets therefore cannot make its predictions on new prompts better. This agrees with the E11 finding that the repeat count removes almost none of that variance.
- **Limitations:** one α value; only 10% of rows affected; duplicating rows changes how `min_child_samples` counts them (the control shares this). True repeated votes on the *same* response pair don't exist in this data, so "repeated voting" can only be approximated by the same prompt.

## 4. High-confidence triage (E16)

Out-of-fold predictions on all 78,640 train + validation rows (v2, 5 seeds). The score is the class probability itself, declared in advance. Intervals come from 1,000 group-bootstrap draws over prompts.

| Class | Top k | Rows | Precision [95% CI] | Base rate | Lift | Min–max across folds | Mean predicted probability | v2 − v1 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| tie | 0.5% | 393 | 0.494 [0.428, 0.547] | 0.152 | 3.25 | 0.41–0.57 | 0.489 | +0.003 [−0.018, +0.020] |
| tie | **1%** | 786 | **0.415 [0.379, 0.453]** | 0.152 | 2.73 | 0.36–0.45 | 0.423 | −0.004 [−0.014, +0.010] |
| tie | 5% | 3,932 | 0.313 [0.299, 0.328] | 0.152 | 2.06 | 0.30–0.32 | 0.312 | −0.000 (n.s.) |
| both_bad | 0.5% | 393 | 0.430 [0.369, 0.481] | 0.117 | 3.69 | 0.41–0.49 | 0.391 | +0.025 [−0.028, +0.066] |
| both_bad | **1%** | 786 | **0.383 [0.342, 0.424]** | 0.117 | 3.28 | 0.34–0.44 | 0.357 | +0.027 [−0.005, +0.065] |
| both_bad | 5% | 3,932 | 0.287 [0.272, 0.305] | 0.117 | 2.46 | 0.27–0.32 | 0.272 | **+0.018 [+0.008, +0.028]** |
| both_bad | 10% | 7,864 | 0.251 [0.240, 0.262] | 0.117 | 2.16 | 0.24–0.27 | 0.237 | **+0.014 [+0.009, +0.020]** |
| no winner | 1% | 786 | 0.575 [0.538, 0.613] | 0.269 | 2.14 | 0.54–0.60 | 0.541 | +0.009 (n.s.) |

**What the flagged rows look like** (top 1% vs all rows):
- **High P(tie):** short prompts (mean 27 vs 111 tokens) and short responses (the shorter one averages 140 vs 542 tokens). 14.5% have identical features on both sides (0.2% overall), 27% are repeated prompts, and no refusals. In other words: greetings and simple questions where both answers look alike. The true labels in this set are 42% tie, 26% A, 23% B and 9% both_bad.
- **High P(both_bad):** 46% contain a refusal (3% overall) and 25% have both responses refusing. Prompts are long (297 tokens), and 51% are repeated. True labels: 38% both_bad, 27% A, 24% B, 11% tie.

**Most confident decisive predictions** (as candidate "suspicious" votes):
- In the top 1% (mean confidence 0.78), the vote agrees with the predicted winner 82.6% of the time. It picks the *other* side 7.5% of the time, and tie or both_bad 9.9%.
- In the top 5%: 75.0% agree and 11.5% pick the other side.

**How to read this**
- **The flags are enriched but not reliable.** Even the top 1% is right only about 4 times in 10 for tie and both_bad. They are useful for prioritizing review, not for automatic decisions.
- **The flags are well calibrated** (predicted 0.42 vs observed 0.415 for tie, 0.36 vs 0.38 for both_bad). The probability itself is therefore an honest estimate of a flag's precision, which is what a triage system needs.
- **Stable across folds:** all five folds stay within ±0.05 of the pooled value at 1%.
- **v2's repeat feature measurably improves both_bad triage at top 5–10%** (+0.018, +0.014, CIs exclude 0). At the top 0.5–1% the gain is about +0.025 but not significant.
- **Suspicious votes can't be confirmed.** The roughly 7.5% of very confident decisive predictions that the vote contradicts are candidates for label noise (the notebook reports that 32.6% of audited votes disagreed with correctness). With no ground truth, they can't be confirmed as noise rather than model error.
- **No macro-F1 gain is possible here.** A top-k rule is a special case of the decision rules already tested in E6, and those were no better than the tuned weights.

## 5. Recommendations

1. **Keep v1 as the model of record and v2 as the post-hoc candidate.** Nothing in this round changes the model, the weights or the submissions.
2. **For the contribution card:** three findings are worth adding as research results.
   - The multi-turn evidence (table in §2), as a documented explanation of the shift.
   - The soft-label null, which strengthens the E11 conclusion that tie and both_bad depend on a per-prompt factor the features don't measure.
   - The triage table at 1%, with calibrated precision of about 0.4.
3. **What could actually move tie and both_bad:** only information outside the current columns, i.e. the text, conversation context or voter identity, and all of these are excluded by the rules. Within the rules, the remaining gains are at the noise level.

## Files

| File | Purpose |
|---|---|
| `e14_soft_labels.py`, `e14_report.py` | Soft-label experiment and its report; `results/e14_soft_labels_rule.txt`, `results/e14_report.json`, `results/oof_e14_*` |
| `e15_multiturn.py` | Multi-turn tests; `results/e15_multiturn.json` |
| `e16_triage.py` | Triage analysis; `results/e16_triage.json` |
