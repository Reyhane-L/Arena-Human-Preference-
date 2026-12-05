"""Replay selected notebook cells in a real Jupyter kernel, with a prelude that recreates the section 0-1 state
from the lab replica (identical features; verified by the exact Stage 3 parity). X_test / y_test are never defined.
usage: python replay.py SPEC.json OUT.ipynb
SPEC = {"cells": [[index, "full"|"defs"|"file:<path>", [names for defs mode]], ...], "model_names": bool}"""
import json, sys, ast, nbformat
from nbclient import NotebookClient
SRC = "arena-preference-project_FINAL_v2.ipynb"
nb_src = json.load(open(SRC))
PRELUDE = r'''
import os, sys, glob
sys.path.insert(0, "/home/claude/arena_lab"); os.chdir("/home/claude/arena_lab")
ENV, DATA_DIR = "local", "/home/claude/arena_lab/data"
''' + "".join(nb_src["cells"][7]["source"]) + r'''
from features import Data, paired_columns, build_pair_features, swap_labels
from features import swap_features as _swap_lab
_D = Data("data/slim.parquet")
df = _D.df.copy()
if os.environ.get("REPLAY_MODEL_NAMES"):
    _names = pd.read_parquet(os.environ["REPLAY_MODEL_NAMES"])
    assert (_names["prompt_group"].to_numpy() == df["prompt_group"].to_numpy()).all(), "model-name file is not row-aligned"
    df["model_a"], df["model_b"] = _names["model_a"].to_numpy(), _names["model_b"].to_numpy()
y_all, groups_all = _D.y_all, _D.groups_all
is_train, is_val, is_test = _D.is_train, _D.is_val, _D.is_test
PAIRS, TOP_LANGUAGES = _D.PAIRS, _D.TOP_LANGUAGES
X_all, ANTI_COLS, SYM_COLS, CTX_COLS = _D.X_all, _D.ANTI_COLS, _D.SYM_COLS, _D.CTX_COLS
swap_features = lambda X: _swap_lab(X, ANTI_COLS)
X_train, X_val = X_all[is_train], X_all[is_val]
y_train, y_val = y_all[is_train], y_all[is_val]
g_train, g_val = groups_all[is_train], groups_all[is_val]
print(f"[lab replay prelude] train {X_train.shape} val {X_val.shape}; test split not exposed; "
      f"lightgbm {lgb.__version__}")
'''
def defs_only(src, names):
    tree = ast.parse(src); keep = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)): keep.append(n)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)) and (not names or n.name in names): keep.append(n)
        elif isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets): keep.append(n)
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))
if __name__ == "__main__":
    spec = json.load(open(sys.argv[1])); out = sys.argv[2]
    nb = nbformat.v4.new_notebook(); nb.cells.append(nbformat.v4.new_code_cell(PRELUDE))
    for idx, mode, *rest in spec["cells"]:
        src = "".join(nb_src["cells"][idx]["source"])
        if mode == "defs": src = defs_only(src, set(rest[0] if rest else []))
        elif mode.startswith("file:"): src = open(mode[5:]).read()
        c = nbformat.v4.new_code_cell(src); c.metadata["source_cell"] = idx; c.metadata["mode"] = mode
        nb.cells.append(c)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", allow_errors=spec.get("allow_errors", False))
    try:
        client.execute()
    finally:
        nbformat.write(nb, out)
