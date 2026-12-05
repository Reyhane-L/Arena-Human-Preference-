<div dir="ltr" style="text-align: left">

### 7.6.4 Learning from the unlabeled competition rows (E20: null)

Same independent design as E18: only the half C_w of the competition features is used for adaptation, the evaluation lenses come from the other half, and held-out rows are never pseudo-labelled. The teacher is the v1 recipe (it reproduces the E18 A0 predictions exactly). Two seeds; differences vs A0 [95% CI]:

| Arm | Primary: macro-F1 top 20% by D_e | Top 20% by D_e2 | Overall macro-F1 | Log loss, top 20% (higher = worse) |
|---|---|---|---|---|
| B1 hard self-training (confident half, weight 0.5) | −0.0017 [−0.0050, +0.0017] | −0.0032 [−0.0065, +0.0003] | −0.0007 | **+0.0045** [+0.0031, +0.0058] |
| B2 soft sharpened self-training | −0.0021 [−0.0060, +0.0018] | −0.0037 [−0.0074, +0.0002] | +0.0003 | **+0.0020** [+0.0009, +0.0030] |
| B3 drop the 15 most shifted features | −0.0021 [−0.0073, +0.0026] | **−0.0050 [−0.0095, −0.0011]** | −0.0007 | **+0.0022** [+0.0012, +0.0032] |

No arm meets the pre-registered claim rule. The mechanism check explains why: on *held-out labelled* rows of the competition-like region, the teacher's confident predictions are right only 46% of the time (model_a 53%, model_b 57%, **tie 27%, both_bad 23%**), so most minority-class pseudo-labels are wrong and the student learns the teacher's errors. B2's gains on tie and both_bad F1 (+0.012, +0.013) are paid for by model_a/model_b and leave macro-F1 unchanged; they are reported as exploratory only.

### 7.6.5 What rounds 4–6 establish, and what remains open

**Established.**
1. The leaderboard gap to first place is within noise; the gap to CV is explained by where the competition rows lie.
2. In that region the model loses *ranking information*, not calibration or decision boundary.
3. Three families of distribution-aware method (re-weighting or sub-setting labelled rows, appropriateness features, learning from unlabeled target rows) do not improve it.
4. A strong prompt- or voter-level component of `tie` and `both_bad` exists, is invisible in the table features, and is not recovered by smoothing the model's own predictions.

**Open.**
- **Model identity (E21 / Bonus A oracle).** How much would knowing which model wrote each answer add, and how much of that do the style features already recover? The experiment is implemented in the Bonus A research cell and needs the model-name columns (see below).
- **Prompt semantics.** Whether the shared per-prompt component is the prompt's meaning or the voter, e.g. whether embedding-space neighbours share votes the way exact repeats do. This needs prompt text, which §7 does not allow; research-only.
- **A hierarchical model** with a prompt-level random effect estimated from repeats inside training. Untested; E23 lowers its prior.
- **Later-turn battles.** No labelled later-turn data exist, so no method here can learn that regime.

**Files** (all in the research bundle delivered with this notebook): `e17_noise.py`, `e17_shift.py`, `e17_diag.py`, `e18_domain.py`, `e18_dat.py`, `e18_report.py`, `e19_appropriate.py`, `e20_ssl.py`, `e20_report.py`, `e22_session_feasibility.py`, `e22_link_value.py`, `e23_mate_smoothing.py`; reports `RESEARCH_ROUND4_LEADERBOARD_GAP.md`, `RESEARCH_ROUND5_DISTRIBUTION_AWARE.md`, `RESEARCH_ROUND6.md`, `SESSION_LINKING_COMPLIANCE.md`; pre-registrations `results/e18_dat_rule.txt`, `results/e19_appropriateness_rule.txt`, `results/e20_ssl_rule.txt`, `results/e23_mate_smoothing_rule.txt`.

</div>
