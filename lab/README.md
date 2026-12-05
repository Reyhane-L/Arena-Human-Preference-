# Lab replica and experiment code

- `src/`: replica of the notebook's features and split (`features.py`, `harness.py`) and every experiment script (`eNN_*.py`). Pre-registration rules are in `results/*_rule.txt`; they were written before each experiment's results.
- `results/`: small result files (JSON, text, CSV). Out-of-fold prediction arrays, trained models and competition predictions are not committed.
- `notebook_build/`: how `notebook/arena-preference-project_FINAL_COMPLETE.ipynb` was assembled from the executed Colab notebook (`build_final.py` verifies that unchanged cells are identical), plus the cell sources and texts.

Scripts expect `data/slim.parquet` (the features file with `winner` and `prompt_group`, no model names) and `data/test_features.csv` next to them. The notebook's test split is never read by any script here.
