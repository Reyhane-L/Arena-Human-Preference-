# Notebook Completion Report

**File:** `arena-preference-project_COMPLETE.ipynb`. It is built from your executed Colab notebook, plus section 7.4b and the card.

**Integrity:**
- 29 cells were changed and 2 new cells inserted. Every other cell is byte-identical to your notebook, checked automatically by `build_final.py`.
- No changed or new cell references `X_test`, `y_test` or `final_report`. The notebook test split was not touched, and validation was not used for any model choice.
- The final method, its single test evaluation and the submissions are unchanged.

## What was completed

| Part | What was done |
|---|---|
| Section 1, ideas & results (cell 27) | Re-ran the interrupted research cell 28; appended the measured results to your text. No new feature group adds information (all macro-AUC deltas ≤ 0.0006). |
| Sections 2–6, "ideas and results" | Written from the outputs of your research cells (and the fixed or re-run ones). Every claim cites a number in the notebook; findings from the lab work outside the notebook are labelled with their file. |
| Section 2 summary (cell 72) | The last paragraph said the feature-count and cost cells had no output. Both now have outputs, so the paragraph was replaced with the real numbers. |
| Section 5, new cell after 150 | Descriptive estimate for "brief request" prompts (train+val, prompt-cluster bootstrap). The pre-registered cell above it correctly declined to fit with 199 rows. |
| Contribution card (7.5) | Rewritten. It no longer proposes rule-breaking ideas (embeddings, judge model) as next steps; adds the diagnostic findings and multi-turn evidence; fixes section references and the validation-use count. |
| Bonus B | Implemented `tune_threshold` (vectorised, ties to the smallest threshold). Ran B.1–B.3; wrote answers 1–3; two new research cells test label noise via repeated prompts, classifier chains, and predicted tags in the vote model. |
| Bonus A | Implemented `CategoricalNB`: it matches scikit-learn's `CategoricalNB` to 1e-14 and keeps `log 0 = -inf` for α = 0 as required. Wrote answers 1–3 from your existing outputs (accuracy, recalls, confusion and style heatmaps). Wrote the research cell. |

## Bugs found and fixed in existing research cells

| Cell | Problem | Fix |
|---|---|---|
| 94 (canonical booster) | Failed its own `invariance < 1e-6` assertion: 24 validation rows have all A−B features zero (`x == swap(x)`), so exact invariance requires P(A) = P(B) there, which the predictor did not enforce. | Average the two class orders on exactly those rows. Re-run: the assertion holds, and all other numbers equal the Colab run exactly. |
| 100 (MirrorTree, never run) | Self-test failed. The *reference* implementation used `sorted(levels[::-1])`, which undid the descending order; the fast implementation was correct. | Removed `sorted`. All 30 self-test cases agree; the cell ran fully. |
| 125 (noise ceiling) | `TypeError`: a comprehension indexed with a leftover global `_c` instead of `_ceil_c`. | One-token fix. Re-running needs the model-name columns (see pending). |
| 166 (MoE; 165 before the insertion) | All tables were printed, then the plot failed (missing per-class F1 columns). | Column selection fixed. The traceback was replaced by a visible note; the numbers are from your run. |
| 99 | The Colab run stopped after the gradient check. | Re-run fully. |
| 101 (Brier decomposition) | Never run. | Run fully. |
| 97, 98, 121 | Not code errors: the Colab session disconnected. | 121 had printed everything, so a note replaces the traceback. 97 and 98 need a re-run (pending, model names). |

## Where the regenerated outputs come from

Cells re-run here were executed in a real Jupyter kernel on a lab replica of the notebook's data. The features and split are identical; this was verified earlier by the exact row-level match of the competition submission.
- Each regenerated output starts with a one-line note saying so.
- LightGBM results reproduce your Colab run exactly (cell 94 matched to all printed decimals).
- scikit-learn models (HistGradientBoosting) can differ in the third decimal because of the library version (1.9.1 here). For example, the section 2.10 baseline macro-AUC is 0.6486 here and 0.6477 in Colab.

## Still pending (needs the model names)

The slim dataset used here has no `model_a` / `model_b`. These cells are ready but could not run:
1. **Bonus A: cells 190–191** (Naive Bayes table) and **cell 195** (research experiments: provider as a vote feature, versions within a provider, features needed). The "ideas and results" text describes the design and states that the numbers are pending.
2. **Section 3: cells 97–98** (position-bias analysis, interrupted by the Colab disconnect).
3. **Section 4: cell 125** (noise ceiling; fixed).

**To finish, either:**
- run in Colab: sections 0–1 and the cells each one depends on, then 97–98, 125, 190–191 and 195. Never run 169 or 173 again.
- or attach `model_names.parquet` (one line in Colab: `df[["model_a", "model_b", "prompt_group"]].to_parquet("model_names.parquet", index=False)`) and I will run them and fill in the results.

## Files

`arena-preference-project_COMPLETE.ipynb`, plus `notebook_completion_bundle.tgz`:
- `build_final.py`, the assembly script with its verification.
- `replay.py` and the `spec_*.json` files.
- All new and fixed cell sources (`cell*.py`).
- The markdown texts (`nbtext/`).
- The replay notebooks with their raw outputs (`results/replay_*.ipynb`).
