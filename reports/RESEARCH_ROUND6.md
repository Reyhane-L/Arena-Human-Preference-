# Research round 6: unlabelled competition data, session linking, and the per-prompt latent

2026-12-05. These are research results only. Nothing in this round changes **v1** (your implementation, leaderboard 0.3473) or **v2** (my post-hoc version, which you uploaded), and nothing touches the notebook test split or the leaderboard.

The three experiments approved today:

| # | Direction | Status |
|---|---|---|
| E20 | Semi-supervised adaptation with unlabelled competition rows | **Done: null** (pre-registered) |
| E22 | Session / voter linking: compliance and value | **Done.** Treated as prohibited. Ceiling measured inside train+val. |
| E23 | Label-free alternative to linking (smoothing over the model's predictions for prompt mates) | **Done: null** (pre-registered, added during E22) |
| E21 | Model-identity upper bound | **Waiting for `model_names.parquet`** |

## E20: semi-supervised adaptation (rule: `results/e20_ssl_rule.txt`)

**Design.**

- The E18 independence split is reused. Only the C_w half of the competition rows is used for adaptation. Evaluation uses the D_e (LightGBM) and D_e2 (logistic) lenses, which were built from the disjoint C_e half before E20 existed.
- Held-out grouped folds of train+val are never pseudo-labelled.
- For each fold the teacher is the A0 model. The script asserts that it reproduces `oof_e18_A0_seed*` exactly, and both seeds passed.
- Teacher decision weights for pseudo-labelling are tuned on the teacher's own early-stopping hold-out.
- There are two seeds per arm. Confidence intervals come from a paired prompt-group bootstrap (B = 500).

**Arms.**

- **B1** hard self-training: the 50% most confident C_w rows, weight 0.5.
- **B2** soft self-training with sharpening (temperature 0.5), applied to all C_w rows with weight 0.5.
- **B3** shift-driver pruning: remove the 15 features that best separate the training rows from C_w, with no pseudo-labels.

Differences vs A0 (estimate [95% CI]):

| Endpoint | B1 hard | B2 soft | B3 pruning |
|---|---|---|---|
| **PRIMARY** macro-F1, D_e top 20% (A0 = 0.3528) | −0.0017 [−0.0050, +0.0017] | −0.0021 [−0.0060, +0.0018] | −0.0021 [−0.0073, +0.0026] |
| macro-F1, D_e2 top 20% | −0.0032 [−0.0065, +0.0003] | −0.0037 [−0.0074, +0.0002] | **−0.0050 [−0.0095, −0.0011]** |
| macro-F1 overall (A0 = 0.3756) | −0.0007 [−0.0022, +0.0007] | +0.0003 [−0.0013, +0.0019] | −0.0007 [−0.0028, +0.0012] |
| log loss, D_e top 20% | **+0.0045 [+0.0031, +0.0058]** | **+0.0020 [+0.0009, +0.0030]** | **+0.0022 [+0.0012, +0.0032]** |
| log loss overall | **+0.0020** [+0.0016, +0.0025] | +0.0003 [−0.0001, +0.0006] | **+0.0021** [+0.0017, +0.0025] |
| tie F1, D_e top 20% | +0.0009 | **+0.0122 [+0.0041, +0.0212]** | **+0.0162 [+0.0075, +0.0261]** |
| both_bad F1, D_e top 20% | −0.0012 | **+0.0134 [+0.0044, +0.0213]** | **−0.0155 [−0.0268, −0.0047]** |

For log loss, higher is worse.

**Verdict.** No arm meets the claim rule (primary CI excludes 0, D_e2 agrees, and overall F1 is not worse):

- All three primary estimates are negative and every CI contains 0.
- All three arms make probabilities worse in the competition-like region.
- B3 is significantly worse on the second lens.

B2's gains on tie and both_bad F1 in the target region are secondary, per-class endpoints. They are paid for by model_a/model_b, so macro-F1 does not move. I report them as exploratory only.

**Mechanism (pre-declared diagnostic).** Self-training can only help if its pseudo-labels are better than noise where it matters. I measured the teacher's confident half on *held-out labelled* rows in the D_e top 20%:

- Overall accuracy is **46%**.
- For model_a and model_b it is 53% and 57%.
- For tie it is **27%**, and for both_bad **23%**, close to their base rates.

So about three quarters of the minority-class pseudo-labels in the target region are wrong, and the student learns the teacher's errors. B3 fails for a different reason. The features that move most between the files (prompt length, the `cat_*` flags, bold totals) are also among those that carry signal. Removing them costs both_bad F1 (−0.016) and does not buy robustness.

**What E18 + E19 + E20 together show.** Three families of distribution-aware method have now been tested against independent lenses:

- reweighting or subsetting the labelled rows (E18)
- task-specific "appropriateness" features (E19)
- learning from the unlabelled target rows (E20)

None improves macro-F1 on competition-like data. The deficit there is not caused by the model failing to focus on the target region. The labels in that region are harder to predict from these features. This agrees with round 4: decision weights re-tuned inside decile 10 give no gain, and the learning curve plateaus at half the data.

## E22: session / voter linking (full analysis: `SESSION_LINKING_COMPLIANCE.md`)

**The data contains no voter or session history.**

- Neither file has a user, session, timestamp or turn column.
- Training ids are random UUIDv4s, and the competition `row_id` is a plain re-index.
- Both files are shuffled. Neighbouring rows share a prompt at 0.85× the random-order rate in the competition file, and neighbouring different-prompt rows agree on the vote at chance (0.3034 vs 0.3042).

**Content links are possible, and inside train+val they are worth a lot** (own labels only, grouped CV, stacker on top of v1 out-of-fold predictions):

| Link | Rows with mates | macro-F1 v1 → + mates' votes | Δ [95% CI] | tie F1 | both_bad F1 |
|---|---|---|---|---|---|
| True prompt group | 10.4% | 0.365 → 0.457 | **+0.092 [+0.077, +0.107]** | 0.266 → 0.380 | 0.331 → 0.513 |
| 54-column fingerprint | 22.1% | 0.376 → 0.409 | **+0.033 [+0.025, +0.042]** | 0.237 → 0.291 | 0.292 → 0.364 |

For the minority classes, this is the largest effect measured in the whole project.

**In the competition it would be worth little, and it is treated as prohibited.**

- Only 5.4% of competition rows have a fingerprint that also occurs in train+val (3.6% for prompts over five words).
- That bounds the overall gain at about +0.002, below the leaderboard noise of 0.0058.
- Transferring training votes defeats the grouped-split protocol and cannot be validated without the leaderboard. It is not a table feature, and it comes close to "reconstructing labels from a source".

The compliance document includes a ready-to-send question for the instructor (English and Persian).

## E23: can the model's *predictions* for prompt mates stand in for their votes? (rule: `results/e23_mate_smoothing_rule.txt`)

This is the label-free, tier-0 version of linking, with the same transductive status as v2's repeat count. Each row's v1 probabilities are smoothed toward the mean prediction of its fingerprint mates in the same "file" (the grouped-CV fold). There were two variants: full smoothing, or smoothing only tie and both_bad. The strength was nested-tuned from {0, 0.2, 0.4, 0.6, 0.8}.

| | macro-F1 overall | Δ vs v1 [95% CI] | macro-F1 on rows with mates (15.7%) |
|---|---|---|---|
| v1 | 0.3766 | | 0.3699 |
| S1 full smoothing | 0.3768 | +0.0002 [−0.0003, +0.0006] | 0.3705 |
| S2 symmetric-mass smoothing | 0.3766 | +0.0000 [−0.0003, +0.0003] | 0.3706 |

The nested search mostly picked a strength of 0 or 0.2. **Null.**

**What E22 and E23 mean together.** On the same rows, the *votes* of the other battles on a prompt add +0.03 to +0.09 macro-F1, while the *model's predictions* for those battles add nothing. The model's predictions for prompt mates are driven by the prompt features the row already has. So the component the battles share is **not in the table's features at all.** It is something about the prompt that the 54 count columns do not encode (its semantics, whether it is answerable), or the person voting. This is a sharper version of the round 4 diagnosis. A large share of the missing tie/both_bad signal is unobservable from this table by construction, not a modelling failure.

## What this changes, and what is still open

- **Official pipeline:** unchanged. v1 stays your method; v2 stays the post-hoc variant. Nothing from E20, E22 or E23 qualifies for a submission.
- **Not yet concluded:**
  1. **E21, model identity.** It tests the remaining large hypothesis: how much of the competition-region deficit is *who is answering*, which the table also hides. It is ready to run as soon as the model-name file arrives.
  2. **Prompt semantics.** If the instructor allows it, prompt text inside training (not the competition) could test whether the shared latent is the prompt or the voter. Embed the prompts and check whether embedding-space neighbours share votes the way exact mates do. This would separate the two explanations above.
  3. **Training-side random effects.** A model that represents the per-prompt latent explicitly during training (e.g., a mixed-effects or multi-task head) could give better-calibrated tie/both_bad probabilities for unseen prompts, even though the latent of a new prompt is unknown. This is untested, and E23 lowers the prior for it.

## Files

- **Experiment scripts:** `e20_ssl.py`, `e20_report.py`, `e22_session_feasibility.py`, `e22_link_value.py`, `e23_mate_smoothing.py`.
- **Rules (written before results):** `results/e20_ssl_rule.txt`, `results/e23_mate_smoothing_rule.txt`.
- **Results:** `results/e20_report.json`, `results/e20_diag_seed{0,1}.json`, `results/oof_e20_*`, `results/e22_*.json`, `results/e23_mate_smoothing.json`.
- **Compliance analysis:** `SESSION_LINKING_COMPLIANCE.md`.
