# Notebook update (rounds 4–6): what changed, what was run, what still needs you

File: `arena-preference-project_FINAL_COMPLETE.ipynb` (211 cells; built from your executed Colab notebook by `build_final.py`, which checks that every cell not listed below is byte-identical to the source).

## What changed in this update
- **New §7.6 "Extended research after the competition submission (rounds 4–6)"**, placed right after the contribution card (4 new cells, after the card):
  - 7.6.1 why the leaderboard is lower than CV (E17), 7.6.2 distribution-aware training (E18) and "appropriate length" features (E19), 7.6.3 session/voter linking and prompt-mate smoothing (E22, E23), 7.6.4 semi-supervised adaptation (E20), 7.6.5 what is established and what is open.
  - The only code cell (7.6.3) is label-free on the competition file and uses only train+val labels. It was run in a real kernel and its output is stored.
  - Everything else in 7.6 is **recorded results from the lab scripts** (stated in the text), not recomputed by notebook cells.
- **Contribution card (7.5)** updated: leaderboard line (v1 = 0.3473; v2 uploaded and scored lower, kept separate), new "what did not work" and "why" bullets, new limitation, new next step.
- v1 and v2 are labelled separately everywhere in 7.6 and the card.
- Earlier completion work (§1–§6 ideas/results, fixed cells 94/100/125/165, Bonus B, etc.) is unchanged from the previous delivery.

## Not touched
Cells 169 and 173 (and every other cell outside the list above) are identical to the source, including outputs. The notebook test split was not used; the new cell never references `X_test`, `y_test` or `final_report`.

## Experiments performed in rounds 4–6 (all pre-registered, none enters v1/v2 or a submission)
| Round | Result |
|---|---|
| E17 noise and shift lens | Gap to first place is noise (SD 0.0058); CV→leaderboard gap follows competition-likeness (decile 10 = 0.344). |
| E18 distribution-aware training | Null or harmful (full weights −0.0118 [−0.0167, −0.0062]). |
| E19 appropriateness features | Null (+0.0002 overall); mechanism contradicted. |
| E20 semi-supervised adaptation | Null (primary −0.0017 to −0.0021, CIs contain 0); pseudo-labels 23–27% right for minority classes. |
| E22 session linking | No voter/session structure in the files. Prompt-mate votes would add +0.092 in train+val but are treated as prohibited; overall value ≈ +0.002. |
| E23 prediction smoothing across prompt mates | Null (+0.0002 [−0.0003, +0.0006]). |

## Still requires your attention
1. **Model-name file is missing, so these cells are not finished:** §3 cells 97–98 (position bias), §4 cell 125 (label inconsistency), and all Bonus A results (Naive Bayes table in cell 190, the research cell, its results text). They currently carry an explicit note saying why, and the code is implemented and verified. I did not invent model names or results.
   - To finish: `df[["model_a","model_b","prompt_group"]].to_parquet("model_names.parquet", index=False)`, send me the file, and I run `sh RUN_WHEN_MODEL_NAMES.sh model_names.parquet`. That also executes the model-identity upper bound (E21). If you run the notebook yourself in Colab, these cells run as they are, since `df` already has the model columns there.
2. **Card blanks:** the number of leaderboard submissions. v2's leaderboard score is still unknown to me; with it, the v1-vs-v2 difference can be judged as noise or a transfer failure.
3. **Compliance question for the instructor** (optional): `SESSION_LINKING_COMPLIANCE.md`.
4. **Reproducibility note:** the §7.6 tables come from lab scripts in the research bundle, not from notebook cells. The notebook itself runs end to end without them.
