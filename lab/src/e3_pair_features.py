"""E3: pair-distance / similarity aggregates and both-low-effort indicators on top of the E2 winner (comboA).
Also E9c: a 'shift-robust' arm that drops the three most-shifted, redundant global token columns.

All new features are functions of existing table columns and are exactly swap-invariant
(|d| and sums over |d|; 'both' indicators are symmetric). Standardisation of d uses scale only (mean fixed at 0),
computed from the training rows' feature values (label-free).

usage: python e3_pair_features.py DATA.parquet ARM [ARM ...] | --report
"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED
from harness import make_folds, panel, GroupBootstrap, m_logloss, m_ap, m_auc, m_macro_auc, save_json, RESULTS
from e2_tuning import CONFIGS, run, compare

WINNER = "comboA"
SHIFTED = ["user_tokens", "assistant_tokens_total", "assistant_token_ratio"]


def extra_features(D, frame_idx_mask):
    df = D.df[frame_idx_mask].reset_index(drop=True)
    X = D.X_all[frame_idx_mask].reset_index(drop=True)
    pair_d = [c for c in D.ANTI_COLS if c != "d_lang_match_prompt"]
    absd = X[pair_d].abs().add_prefix("abs_")
    scale = X[pair_d].std().replace(0, 1)              # label-free; mean fixed at 0 keeps exact invariance
    Z = X[pair_d] / scale
    names = [c[2:] for c in pair_d]
    agg = pd.DataFrame({
        "dist_l1": Z.abs().sum(1), "dist_l2": np.sqrt((Z ** 2).sum(1)), "dist_max": Z.abs().max(1),
        "n_equal": (X[pair_d] == 0).sum(1),
        "n_both_zero": sum(((X[f"max_{n}"] == 0).astype(int)) for n in names),
        "len_ratio_abs": X["d_ds_tokens"].abs(), "len_ratio_small": (X["d_ds_tokens"].abs() < 0.1).astype(float),
    })
    def both(col): return ((df[f"a_{col}"] > 0) & (df[f"b_{col}"] > 0)).astype(float)
    def either(col): return ((df[f"a_{col}"] > 0) ^ (df[f"b_{col}"] > 0)).astype(float)
    short = lambda s: (df[f"dataset_{s}_tokens"] < 50)
    eff = pd.DataFrame({
        "both_refusal": both("has_refusal"), "one_refusal": either("has_refusal"),
        "both_near_empty": both("is_near_empty"), "both_truncated": both("is_truncated"),
        "n_both_failures": both("has_refusal") + both("is_near_empty") + both("is_truncated"),
        "both_short_but_detailed_req": ((short("a") & short("b")) & (df["prompt_requests_detailed"] > 0)).astype(float),
        "both_no_code_but_code_req": ((df["a_code_delimiters"] == 0) & (df["b_code_delimiters"] == 0)
                                      & (df["prompt_requests_code"] > 0)).astype(float),
        "both_long_but_brief_req": ((~short("a") & ~short("b")) & (df["dataset_a_tokens"] > 400) &
                                    (df["dataset_b_tokens"] > 400) & (df["prompt_requests_brief"] > 0)).astype(float),
    })
    return {"absd": absd, "agg": agg, "eff": eff}


ARMS = {"absd": ["absd"], "agg": ["agg"], "eff": ["eff"], "agg_eff": ["agg", "eff"], "all": ["absd", "agg", "eff"],
        "shift_robust": None}

if __name__ == "__main__":
    D = Data(sys.argv[1]); X, y, g = D.train(); folds = make_folds(y, g)
    blocks = extra_features(D, D.is_train)
    params, aug = CONFIGS[WINNER]
    if sys.argv[2] == "--report":
        ref = np.load(os.path.join(RESULTS, f"oof_e2_{WINNER}.npz"))["P"]
        others = {a: np.load(os.path.join(RESULTS, f"oof_e3_{a}.npz"))["P"] for a in ARMS
                  if os.path.exists(os.path.join(RESULTS, f"oof_e3_{a}.npz"))}
        bs = GroupBootstrap(g, B=300)
        rows = compare(y, g, ref, others, bs)
        # S1 (decisive vs no-winner) AUC: P(tie)+P(both_bad) vs y>=2
        s1 = lambda yy, P: m_auc(1)((yy >= 2).astype(int), np.c_[1 - P[:, 2] - P[:, 3], P[:, 2] + P[:, 3]])
        for r in rows:
            d = bs.diff(s1, y, others[r["config"]], ref); r["d_S1_auc"] = f"{d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
        rows.append({"config": f"REF {WINNER}", "S1_auc": round(s1(y, ref), 4),
                     **{k: round(v, 4) for k, v in panel(y, ref).items() if k in ("log_loss", "macro_auc", "ap_tie", "ap_both_bad")}})
        save_json(rows, "e3_report.json"); print(pd.DataFrame(rows).to_string())
    else:
        for arm in sys.argv[2:]:
            t0 = time.time()
            if arm == "shift_robust":
                Xa = X.drop(columns=SHIFTED)
            else:
                Xa = pd.concat([X] + [blocks[b] for b in ARMS[arm]], axis=1)
            P, meta = run(D, Xa, y, g, folds, arm, params, aug, tag="e3")
            print(arm, Xa.shape[1], round(time.time() - t0), "s", {k: round(v, 4) for k, v in panel(y, P).items()
                  if k in ("log_loss", "macro_auc", "ap_tie", "ap_both_bad")})
