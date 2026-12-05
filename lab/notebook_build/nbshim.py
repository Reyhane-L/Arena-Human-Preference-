"""Recreates the notebook's global variables from the lab replica so notebook cells can be run unchanged.
The test split is NOT exposed (no X_test / y_test); is_test exists only so masks can exclude it."""
import json, numpy as np, pandas as pd, time, os
from features import Data, SEED, LABELS, K, SWAP_PERM, GLOBAL_COLS, swap_features as _swap
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, recall_score, precision_score, confusion_matrix, log_loss

def make_ns(parquet="data/slim.parquet"):
    D = Data(parquet)
    ns = dict(np=np, pd=pd, time=time, os=os, SEED=SEED, LABELS=LABELS, K=K, SWAP_PERM=SWAP_PERM, GLOBAL_COLS=GLOBAL_COLS,
              make_pipeline=make_pipeline, StandardScaler=StandardScaler, LogisticRegression=LogisticRegression,
              HistGradientBoostingClassifier=HistGradientBoostingClassifier, HistGradientBoostingRegressor=HistGradientBoostingRegressor,
              f1_score=f1_score, roc_auc_score=roc_auc_score, accuracy_score=accuracy_score, recall_score=recall_score,
              precision_score=precision_score, confusion_matrix=confusion_matrix, log_loss=log_loss,
              display=lambda x: print(x.to_string() if hasattr(x, "to_string") else x),
              df=D.df, X_all=D.X_all, y_all=D.y_all, groups_all=D.groups_all, is_train=D.is_train, is_val=D.is_val,
              is_test=D.is_test, ANTI_COLS=D.ANTI_COLS, SYM_COLS=D.SYM_COLS, CTX_COLS=D.CTX_COLS, PAIRS=D.PAIRS,
              X_train=D.X_all[D.is_train].reset_index(drop=True), X_val=D.X_all[D.is_val].reset_index(drop=True),
              y_train=D.y_all[D.is_train], y_val=D.y_all[D.is_val], g_train=D.groups_all[D.is_train], g_val=D.groups_all[D.is_val],
              swap_features=lambda X: _swap(X, D.ANTI_COLS))
    return ns

def nb_cell(i, path="arena-preference-project_FINAL_v2.ipynb"):
    return "".join(json.load(open(path))["cells"][i]["source"])

import ast
def exec_defs(ns, cell_index, names, path="arena-preference-project_FINAL_v2.ipynb"):
    """Execute only the top-level definitions `names` (functions or assignments) of a notebook cell."""
    tree = ast.parse(nb_cell(cell_index, path))
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(getattr(t, "id", None) in names for t in node.targets):
            keep.append(node)
    exec(compile(ast.Module(body=keep, type_ignores=[]), f"cell{cell_index}", "exec"), ns)

def full_ns():
    import lightgbm as lgb
    ns = make_ns(); ns.update(lgb=lgb, HAS_LGB=True)
    exec_defs(ns, 30, {"macro_f1"}); exec_defs(ns, 33, {"evaluate", "macro_auc"}); exec_defs(ns, 84, {"booster"})
    exec_defs(ns, 105, {"WEIGHT_GRID", "apply_weights", "tune_class_weights"})
    return ns
