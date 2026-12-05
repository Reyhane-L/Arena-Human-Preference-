# Research reports

Read in this order. Version labels used throughout: **v1** = the frozen method in the notebook (cell 171), the one run in Colab (public leaderboard 0.3473); **v2** = v1 + one repeated-prompt feature (post-hoc, section 7.4b); **v3 (blend)** = v2 + XGBoost + MLP blend (post-hoc, round 7; did not meet its pre-registered macro-F1 rule).

| Report | Content |
|---|---|
| EXPERIMENT_RESULTS.md | E0–E9: tuning, features, specialist heads, structured model, decision layer, calibration, shift |
| FINAL_REPORT.md | The frozen v1 method and its single test-split evaluation |
| IMPROVEMENT_IDEAS.md / IMPROVEMENT_RESULTS.md | E10–E13: v2 and its evidence |
| RESEARCH_ROUND3.md | E14–E16: label noise, multi-turn shift, triage |
| RESEARCH_ROUND4_LEADERBOARD_GAP.md | E17: why the leaderboard is lower than CV |
| RESEARCH_ROUND5_DISTRIBUTION_AWARE.md | E18–E19: distribution-aware training, appropriateness features |
| RESEARCH_ROUND6.md | E20, E22, E23: semi-supervised adaptation, session linking, prompt-mate smoothing |
| SESSION_LINKING_COMPLIANCE.md | Why cross-file label linking is treated as prohibited |
| RESEARCH_ROUND7_ENSEMBLE.md | E24: heterogeneous ensemble (v3 blend) |
| NOTEBOOK_COMPLETION_REPORT.md / NOTEBOOK_UPDATE_REPORT_R6.md | What was changed in the notebook and why |
