"""E8a: seed ensemble of the frozen ranker (comboA on the shift-robust feature set). Same folds and ES split;
only the model seed varies. usage: python e8_seeds.py DATA.parquet SEED [SEED ...] | --report"""
import sys, os, json, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED
from harness import make_folds, run_oof, panel, GroupBootstrap, save_json, RESULTS
from e2_tuning import CONFIGS, BASE, make_fit_fn, compare
from e3_pair_features import SHIFTED

if __name__ == "__main__":
    D = Data(sys.argv[1]); X, y, g = D.train(); folds = make_folds(y, g); X = X.drop(columns=SHIFTED)
    params, _ = CONFIGS["comboA"]; p = {**BASE, **params}
    if sys.argv[2] == "--report":
        Ps = [np.load(os.path.join(RESULTS, "oof_e3_shift_robust.npz"))["P"]]
        Ps += [np.load(os.path.join(RESULTS, f"oof_e8_seed{s}.npz"))["P"] for s in (1, 2, 3, 4)
               if os.path.exists(os.path.join(RESULTS, f"oof_e8_seed{s}.npz"))]
        ens = np.mean(Ps, 0); np.savez_compressed(os.path.join(RESULTS, "oof_FINAL_ranker.npz"), P=ens)
        rows = compare(y, g, Ps[0], {f"ens{len(Ps)}": ens})
        rows.append({"config": "single seed", **{k: round(v, 4) for k, v in panel(y, Ps[0]).items()
                                                 if k in ("log_loss", "macro_auc", "ap_tie", "ap_both_bad")}})
        save_json(rows, "e8_seeds_report.json"); print(pd.DataFrame(rows).to_string())
    else:
        for s in map(int, sys.argv[2:]):
            t0 = time.time()
            P, _ = run_oof(f"e8_seed{s}", lambda f: lgb.LGBMClassifier(random_state=1000 * s + f, **p), X, y, folds,
                           D.ANTI_COLS, fit_fn=make_fit_fn(g, D.ANTI_COLS, False))
            print(s, round(time.time() - t0), "s")
