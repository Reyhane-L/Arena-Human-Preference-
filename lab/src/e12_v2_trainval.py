"""E12 (approved 2026-12-02): pipeline v2 = frozen v1 recipe + ONE transductive feature `clu_n_other`
(log1p of the number of OTHER rows in the same file with an identical prompt_*/cat_* fingerprint; no labels used).

  cv     : identical to Stage 1 (train+val, StratifiedGroupKFold(5, seed 42), 5 seeds, model_seed rule, TTA)
           -> honest OOF estimate, final decision weights, paired difference vs Stage 1 (v1) OOF.
           The feature is computed inside each CV fold ("file" = fold, about 15.7k rows), never across folds.
  final  : refit on all train+val (feature computed within the same 5 fold-files) and predict the competition file
           (feature computed within the competition file). Writes submission_v2.csv. No notebook-test rows anywhere.
usage: python e12_v2_trainval.py cv SEED [SEED ...] | report | final
"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K, LABELS, swap_features, SWAP_PERM
from harness import (make_folds, tta_proba, panel, GroupBootstrap, tune_class_weights, apply_weights, macro_f1,
                     nested_decision, _ap, _auc, m_logloss, RESULTS)
from stage1_cv_trainval import fit_recipe, model_seed
from e3_pair_features import SHIFTED
from e10_cluster import fingerprint, cluster_features
import final_pipeline as fp_v1

D = Data("data/slim.parquet")
m_tv = D.is_train | D.is_val
X, y, g, isval = D.trainval(); X = X.drop(columns=SHIFTED)
raw = D.df[m_tv].reset_index(drop=True); fpr = fingerprint(raw)
folds = make_folds(y, g)
clu = np.zeros(len(y), "float32")
for _, te in folds:
    clu[te] = cluster_features(fpr[te], X.iloc[te], "count")["clu_n_other"].to_numpy()
Xv2 = X.assign(clu_n_other=clu)
cmd = sys.argv[1]

if cmd == "cv":
    for s in map(int, sys.argv[2:]):
        path = os.path.join(RESULTS, f"oof_e12_v2_tv_seed{s}.npz")
        if os.path.exists(path): print("cached", s); continue
        P = np.zeros((len(y), K)); meta = []
        for f, (tr, te) in enumerate(folds):
            t0 = time.time()
            mdl, it, n = fit_recipe(Xv2.iloc[tr], y[tr], g[tr], model_seed(s, f))
            P[te] = tta_proba(mdl, Xv2.iloc[te], D.ANTI_COLS)
            meta.append({"fold": f, "es_best_iter": it, "refit_trees": n, "s": round(time.time() - t0)}); print(s, meta[-1], flush=True)
        np.savez_compressed(path, P=P, meta=json.dumps(meta))

elif cmd == "report":
    P2 = np.mean([np.load(os.path.join(RESULTS, f"oof_e12_v2_tv_seed{s}.npz"))["P"] for s in range(5)], 0)
    P1 = np.load(os.path.join(RESULTS, "oof_stage1_tv_ensemble.npz"))["P"]
    bs = GroupBootstrap(g, B=500)
    w2 = tune_class_weights(P2, y)
    n2, _ = nested_decision(P2, y, folds); n1, _ = nested_decision(P1, y, folds)
    M = {"log_loss": m_logloss, "tie_AP": lambda a, b: _ap(a == 2, b[:, 2]), "both_bad_AP": lambda a, b: _ap(a == 3, b[:, 3]),
         "macro_AUC": lambda a, b: float(np.mean([_auc(a == c, b[:, c]) for c in range(K)])),
         "nowinner_AUC": lambda a, b: _auc(a >= 2, b[:, 2] + b[:, 3])}
    out = {"v2": {k: f(y, P2) for k, f in M.items()}, "v1": {k: f(y, P1) for k, f in M.items()},
           "v2_nested_f1_ci": bs.ci(macro_f1, y, n2), "v1_nested_f1": macro_f1(y, n1),
           "delta_v2_minus_v1": {**{k: bs.diff(lambda a, b, f=f: f(a, b), y, P2, P1) for k, f in M.items()},
                                 "nested_f1": bs.diff(macro_f1, y, n2, n1)},
           "v2_final_weights": (w2 / w2[0]).tolist(), "v2_non_nested_f1": macro_f1(y, apply_weights(P2, w2)),
           "v2_panel_nested": {k: v for k, v in panel(y, P2, n2).items() if k.startswith(("f1_", "precision_", "recall_", "pred_share"))},
           "v1_panel_nested": {k: v for k, v in panel(y, P1, n1).items() if k.startswith(("f1_", "precision_", "recall_", "pred_share"))},
           "share_rows_with_repeat_in_fold_files": float((clu > 0).mean())}
    json.dump(out, open(os.path.join(RESULTS, "e12_v2_report.json"), "w"), indent=1); print(json.dumps(out, indent=1))

elif cmd == "final":
    rep = json.load(open(os.path.join(RESULTS, "e12_v2_report.json")))
    W = np.asarray(rep["v2_final_weights"])
    tr_mask = (~isval)
    fm = fp_v1.fit_final(Xv2[tr_mask].reset_index(drop=True), y[tr_mask], g[tr_mask],
                         Xv2[~tr_mask].reset_index(drop=True), y[~tr_mask], g[~tr_mask],
                         swap_fn=lambda Z: swap_features(Z, D.ANTI_COLS), swap_perm=SWAP_PERM, log=lambda r: print(r, flush=True))
    out = os.path.join(RESULTS, "final_model_v2"); fp_v1.save_model(fm, out, W)
    comp = pd.read_csv("data/test_features.csv")
    Xc = D.featurize(comp.drop(columns=["row_id"]), D.columns)
    Xc["clu_n_other"] = cluster_features(fingerprint(comp), Xc, "count")["clu_n_other"].to_numpy()   # within the competition file
    P = fm.proba_fn(Xc); pred = (P * W).argmax(1)
    sub = pd.DataFrame({"row_id": comp["row_id"].to_numpy(), "winner": [LABELS[c] for c in pred]})
    sub.to_csv(os.path.join(out, "submission_v2.csv"), index=False)
    np.savez_compressed(os.path.join(out, "competition_proba_v2.npz"), P=P, row_id=comp["row_id"].to_numpy())
    v1 = pd.read_csv(os.path.join(RESULTS, "final_model", "submission_lab_parity.csv"))
    rep_c = Xc["clu_n_other"].to_numpy() > 0
    info = {"pred_share": sub.winner.value_counts(normalize=True).reindex(LABELS).round(4).to_dict(),
            "rows_changed_vs_v1": int((sub.winner != v1.winner).sum()),
            "rows_changed_vs_v1_repeat_rows": int(((sub.winner != v1.winner) & rep_c).sum()),
            "competition_rows_with_repeat": int(rep_c.sum()), "weights": W.tolist(),
            "trees": [(s_["es_best_iter"], s_["refit_trees"]) for s_ in fm.meta["per_seed"]]}
    meta = json.load(open(os.path.join(out, "final_model_meta.json"))); meta.update(info)
    json.dump(meta, open(os.path.join(out, "final_model_meta.json"), "w"), indent=1); print(json.dumps(info, indent=1))
