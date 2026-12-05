# Improvement Ideas: tie, both_bad and the competition shift

**Date:** 2026-12-02. **Status:** research and diagnostics only. No model was trained, the notebook test split and validation were not used for any choice, and the leaderboard was not touched. The diagnostics use only the existing out-of-fold predictions on train + validation (`results/oof_stage1_tv_ensemble.npz`) and the unlabeled competition features. The code is in `diag_ideas.py`, and its output is in `results/diag_ideas.json`.

Inputs I reread for this: `FINAL_REPORT.md`, `EXPERIMENT_RESULTS.md`, `MODEL_RESEARCH_AND_SELECTION.md` (§5 on tie and both_bad), and the notebook (project description, §5.1–5.5 and §6 answers, the bonus sections' idea prompts, §7 rules).

---

## 1. What the evidence says the bottleneck is

### 1.1 The weak decision is "is there a winner at all?"

I split the final model's out-of-fold probabilities into the three sub-decisions (78,640 rows):

| Sub-decision | AUC |
|---|---|
| A vs B, given a decisive vote | 0.708 |
| tie vs both_bad, given no winner | 0.676 |
| **no winner (tie ∪ both_bad) vs decisive** | **0.604** |
| tie vs decisive (both_bad excluded) | 0.626 |
| both_bad vs decisive (tie excluded) | 0.643 |

The model separates the two kinds of no-winner from each other reasonably well. **What it can't do is tell that a battle will have no winner.** Every idea below should be judged by whether it adds information to that decision.

### 1.2 The model is calibrated in every bucket the features describe

The observed and predicted tie and both_bad rates agree within 0.002–0.02 across:
- prompt language;
- `cat_if_score`;
- number of refusing responses (both_bad rises 0.114 → 0.185 → 0.314 and the model tracks it);
- quintiles of the shorter response's length.

So the information in each row's own features is already used. Gains have to come from **information that sits outside the row**.

### 1.3 New finding: a strong prompt-level effect the model cannot see

For rows whose prompt appears in other battles too, I compared each row's label with the labels of the *other* battles on the same prompt:

| Other battles on the same prompt | Rows | Observed tie rate | Model's tie prediction | Observed both_bad rate | Model's both_bad prediction |
|---|---|---|---|---|---|
| none have this label | 6.1k / 5.7k | 0.092 | 0.150 | 0.101 | 0.119 |
| some (≤ half) have this label | 1.2k / 1.2k | 0.189 | 0.168 | 0.258 | 0.143 |
| most (> half) have this label | 0.8k / 1.2k | **0.428** | 0.185 | **0.533** | 0.154 |

When the other battles on a prompt were mostly ties, the tie rate is 43% but the model predicts 19%. For both_bad it is 53% against 15%.

There is a large shared component of "no winner" per prompt, and possibly per voter, since a repeated prompt is often the same person re-asking. The row features miss it. This is the clearest statement yet of *why* tie and both_bad are hard: much of the signal is a latent property of the prompt or the voter, not of the two responses.

### 1.4 New finding: repeated prompts carry both_bad signal the model misses

| Battles with this prompt | Rows | Observed both_bad | Predicted both_bad | Observed tie | Predicted tie |
|---|---|---|---|---|---|
| 1 | 70,498 | 0.108 | 0.115 | 0.154 | 0.152 |
| 2 | 3,616 | **0.187** | 0.130 | 0.140 | 0.154 |
| 3–4 | 2,565 | **0.203** | 0.132 | 0.137 | 0.158 |
| 5–10 | 1,712 | **0.176** | 0.119 | 0.146 | 0.162 |
| > 10 | 249 | 0.161 | 0.117 | 0.116 | 0.145 |

The notebook noted the raw rate gap (19.1% vs 10.8%). What is new is that **the model does not absorb it**: on repeated prompts it under-predicts both_bad by 5–7 points and over-predicts tie by 1.5–3 points.

### 1.5 New finding: repeats can be detected from the columns, and the signal is worth about as much as all our tuning

The prompt text isn't available at prediction time, but a **fingerprint** can be built by hashing all `prompt_*` and `cat_*` columns.
- On train + val + test, it matches the true repeated-or-not status for 86% of rows.
- Its counts correlate 0.48 with the true counts (log scale).
- Short generic prompts collide, so it over-counts.

**Value, measured without retraining.** I applied a per-bucket class recalibration, fitted on 4 folds and applied to the 5th, then tuned nested weights:

| Correction | Nested macro-F1 | Δ vs final [95% CI] | Log loss | both_bad AP | Tie AP |
|---|---|---|---|---|---|
| none (final model) | 0.3766 | — | 1.1944 | 0.1961 | 0.2329 |
| by fingerprint count (available from the columns) | 0.3786 | **+0.0020 [+0.0004, +0.0037]** | 1.1934 | 0.2005 | 0.2332 |
| by true repeat count (oracle; needs the text) | 0.3795 | +0.0028 [+0.0011, +0.0049] | 1.1925 | 0.2046 | 0.2338 |

This is a crude bucket correction, not a feature inside the booster. Even so, its gain is about the size of the entire comboA gain over the notebook booster (+0.0034).

**Caveat for the competition.** The competition file has far fewer fingerprint repeats: 91.4% singletons, against 82.6% in train + val subsampled to the same size by whole prompts. The gain should be smaller on the leaderboard than on notebook-style data.

### 1.6 New finding: the competition file looks like later turns of conversations

The notebook says the dataset keeps **only the first evaluation of each conversation**, so all training rows are single-turn. Two ratios point the other way for the competition file:

| | Train + val | Competition |
|---|---|---|
| Rows with `user_tokens` > 1.5 × prompt tokens | 19.5% | **89.6%** |
| Rows with `dataset_a_tokens` > 1.5 × `a_token_count` | 18.0% | 28.6% |

- **Why the ratios differ in training at all.** The two counters use different tokenizers, so the training ratio already spreads from 0.74 to 1.83.
- **Hypothesis.** The competition rows are later evaluations (evaluation order > 1) of conversations, where `user_tokens` counts every user turn and the `prompt_*` and `a_`/`b_` features describe the latest turn. This would explain most of the adversarial AUC of 0.988.
- **Consequence.** The leaderboard tests the model on a population it never saw: voters in mid-conversation, with different reasons for tie and both_bad. Nothing in the current pipeline can adapt to that, by design (§4).
- **Protocol warning.** The public 140k source dataset very likely contains these later-turn battles *with labels*. Using it in any form would amount to reconstructing competition labels, which the rules forbid. I have not touched it, and none of the ideas below use it.

### 1.7 Small finding: identical responses

When all 47 A−B differences are exactly zero (131 rows), the tie rate is 0.695 and the model predicts 0.503. Too few rows to matter for macro-F1. E3 already tested an "equal features" count and found it null.

---

## 2. Ideas, ranked by expected value for tie and both_bad

Each idea lists the hypothesis, the evidence for it, the design, its cost, and its **protocol status**:
- **OK**: clearly within the rules.
- **ASK**: needs your ruling, or the instructor's.
- **NO**: forbidden.

### Tier A: grounded in the new findings

**A1. Prompt-cluster features (transductive "collective inference")**
- **Hypothesis.** The prompt or voter latent in §1.3 can be partly recovered without labels, from the *features of the other battles that share the prompt fingerprint*. If every model wrote a short, refusing or repetitive answer to this prompt, the prompt is probably hard or adversarial, and both_bad is likely. If all the responses to a prompt look alike, a tie is more likely.
- **Features**, computed within the set being predicted:
  - fingerprint count;
  - leave-one-out means, across the other battles in the cluster, of refusal, `is_near_empty`, the minimum length, repetition density, and the |A−B| length gap;
  - how much this battle's responses deviate from the cluster mean.
- **Evidence.** §1.3–1.5. A count-only bucket correction is already significant (+0.0020).
- **Design.** Build the features within each fold's held-out part, so counts never cross the train/held-out boundary. Run grouped CV on train with the frozen comboA, and adopt using the existing pre-registered bar. Do a separate transfer check: compare the feature distributions in the competition file. Expected about +0.002 to +0.005 macro-F1 in-distribution, and less on the leaderboard (§1.5).
- **Cost.** About 1 hour.
- **Status: ASK.** The rule allows features "you build from these columns", and these use only columns. But they are **transductive**: a row's feature depends on the other rows in the same file. The values shift with the file's size and makeup (competition 26k rows vs notebook test 14k). I'd treat it as allowed only with an explicit ruling.

**A2. Context-conditional decision rule**
- **Hypothesis.** One set of weights for all rows is suboptimal when no-winner rates differ by context (repeated prompts, refusals).
- **Design.** Diagonal weights per small bucket (for example fingerprint count × refusal), nested on the out-of-fold predictions. It needs no retraining.
- **Evidence.** It is the decision-layer twin of A1. §1.2 says the model is already calibrated across most context buckets, so the gain should come only from the repeat buckets.
- **Cost.** Minutes. **Status:** OK if it uses only fingerprint *count* buckets. Same ASK as A1 for the count itself.

### Tier B: different problem formulations

**B1. Latent voter types (Dawid–Skene / crowdsourcing view)**
- **Hypothesis.** Votes come from a mix of voter types (decisive, tie-prone, harsh). Each type turns the same response pair into a different label distribution. The repeated-prompt clusters are likely the same voter re-asking, and they reveal the types.
- **Design.**
  - Fit a mixture with K = 2–3 types on train, using clusters as pseudo-annotators: the voter type is shared within a cluster, and each type has its own class-confusion matrix applied to the booster's probabilities.
  - At prediction time, infer a cluster's type from its pooled features (A1). Singletons fall back to the mixture average.
- **Value even if the gain is null.** It gives the report an estimate of how much of the tie and both_bad uncertainty is **voter heterogeneity** rather than response quality.
- **Cost.** 1–2 days. **Status:** ASK (it depends on A1's clusters).

**B2. Noise-aware training with an estimated transition matrix**
- **Design.** Estimate a 4×4 label-noise matrix from the same-prompt agreement, then train the booster with forward-corrected log loss (a custom objective).
- **Honest prior.** Under class-conditional noise this mostly fixes calibration and leaves the ranking alone, so the macro-F1 gain should be small. Worth it only as a scientific check on "is it noise or missing information?"
- **Cost.** About half a day. **Status:** OK.

**B3. Robust (minimax) decision weights for an unknown target population**
- **Hypothesis.** We can't estimate the competition's class priors (forbidden), but we can choose weights that do well across *any* priors in a plausible band. For example, maximize the worst-case macro-F1 over tie and both_bad shares in ±30% of training.
- **Evidence.** E6 showed ±20% prior changes move macro-F1 by at most 0.003, so the expected gain is small. The benefit is robustness on the shifted leaderboard without looking at the competition file.
- **Cost.** About 1 hour, on the existing out-of-fold predictions. **Status:** OK, since it estimates nothing from the competition file. Flagged anyway because it is shift-motivated.

### Tier C: shift-focused, for the leaderboard

**C1. Shift-invariant representation (feature selection, not reweighting)**
- **Hypothesis.** If the competition rows are later turns (§1.6), the conversation-level columns are measuring different things there. Candidates: `user_tokens`-like totals, the `dataset_*` token counts, and possibly the `cat_*` labels, which shift a lot (`cat_if_score` median 1 → 3). The per-response `a_`/`b_` features are more comparable across the two files.
- **Design.**
  - Rank feature blocks by their shift (adversarial importance) against their in-distribution importance.
  - Remove blocks one at a time and measure the in-distribution CV cost against the drop in adversarial AUC.
  - Pre-register a rule, e.g. drop a block if the CV log-loss cost is < 0.001. This extends the 3-column drop you already approved.
- **Cost.** About 2 hours. **Status: ASK.** It uses the competition features to *choose features*, not to reweight. It is the same kind of decision as the earlier 3-column drop, but you should confirm that it fits your "document, don't correct" decision.

**C2. Shift-aware evaluation lens**
- **Design.** Report CV performance on the training rows that look most like competition rows (top adversarial scores) as a proxy for leaderboard behaviour.
- **Status: ASK**, for the same reason as C1. I would use it only to *report*, never to select.

### Tier D: new architectures and representations

The evidence for these is weak. E4 and E5 showed that more model capacity doesn't help with these features. I list them for completeness and expect little.

**D1. Tabular foundation models (TabPFN-style in-context learners).** Strong on small, noisy tables, and possibly a source of ensemble diversity. They would likely need subsample-ensembling at 78k rows, and I would check the current row limits first. Expect +0.001 to +0.003 AUC from a blend at best. **Status:** OK. **Cost:** GPU, about half a day.

**D2. Set or cross-attention model over the two responses plus the prompt cluster.** This is the neural version of A1: attention over all responses to the same prompt fingerprint, so the model sees "what other models answered". It only makes sense if A1 shows signal. **Status:** ASK (as A1).

**D3. Direct macro-F1 surrogate loss (soft-F1).** E6 showed that the decision layer already gets to near the best achievable F1 from these probabilities. **Expect nothing; not recommended.**

### Tier E: ruled out

- **Any use of the 140k text dataset or of later-turn battles** (labels for the competition rows): **NO**.
- **Text or LLM-judge features:** NO under the rules, and the competition file has no text.
- **Provider prediction as a feature** (bonus section A's suggestion): technically built from style columns, but it reintroduces model identity through the back door, against the no-model-names rule. **NO**, unless the instructor explicitly allows it.
- **Covariate-shift reweighting, prior estimation:** NO (your decision).

---

## 3. What this can and cannot change

- **The notebook test result is locked.** The test split was used once through `final_report`. Any new method cannot be scored there again without breaking the protocol. New results would be reported as **post-hoc CV evidence** in the contribution card.
- **Validation has been used twice.** New choices should rest on grouped CV over train + val, with the existing adoption bar.
- **On the leaderboard,** submitting a changed model and keeping the better live score is selection on the leaderboard. If you want to submit an improved model, the decision should be made from CV *before* submitting, and only one extra submission sent.
- **Realistic ceiling.** The oracle in §1.5, which knows the true repeat counts, adds only +0.003 macro-F1. The same-prompt table shows that the missing information is mainly a per-prompt or per-voter latent. **No idea here is likely to make tie recognizable above the trivial level overall.** The aim is a modest, honest gain, mostly on both_bad, plus a clearer scientific explanation.

---

## 4. Recommended order

1. **A1 + A2: prompt-cluster features and a context-conditional rule**, after a ruling on transductive features. Highest grounded value: a significant gain is already shown by a crude version. About 1–2 hours.
2. **C1: shift-invariant feature selection**, if you allow using competition features for feature choice. It is the only lever on the leaderboard gap.
3. **B1: latent voter types.** The best scientific contribution for the report (how much of tie and both_bad is about the voter), even if the F1 gain is null.
4. **B3: minimax weights.** Cheap robustness check.
5. D1 / B2 only if time remains.

## 5. Decisions needed

1. **Transductive prompt-cluster features (A1, A2, B1, D2).** Are features computed from *other rows of the same file* allowed? I recommend asking the instructor. My reading is that the wording permits it, but it is a gray area.
2. **Shift-motivated feature selection (C1, C2).** Allowed, given your earlier "document, don't correct" decision?
3. **Reporting.** OK to report any new gains as post-hoc CV evidence only, with no second test evaluation and at most one extra leaderboard submission decided in advance?
