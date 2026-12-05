"""E5 (alternative A1): structured latent-utility model (Siamese scorer + Davidson-style tie + both_bad hurdle).

Per-response encoder  h = enc([x_resp, ctx])   (shared for A and B -> exact swap equivariance)
  u = w_u.h (utility), q = w_q.h (acceptability)
  Delta = u_A - u_B
  P(both_bad) = sigmoid( BB([ctx, q_A+q_B, max q, min q, h_A+h_B]) )            # absolute hurdle
  given not both_bad: softmax([Delta/2, -Delta/2, nu])                            # Davidson-style tie
Variants for the tie term nu (the scientific question: are ties 'closeness' or 'context' driven?):
  full            nu = MLP([ctx, |Delta|, h_A+h_B, |h_A-h_B|])
  ctx_only        nu = MLP([ctx, h_A+h_B])                      (no closeness information)
  closeness_only  nu = b + MLP([|Delta|, |h_A-h_B|])            (no prompt context)
Training: Adam, grouped inner ES holdout (15% of fold's training groups), train-only grouped 5-fold OOF.
usage: python e5_structured.py DATA.parquet VARIANT [VARIANT...] | --report
"""
import sys, os, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K, GLOBAL_COLS
from harness import make_folds, panel, GroupBootstrap, save_json, RESULTS, m_logloss, macro_f1
from e2_tuning import compare
from e3_pair_features import SHIFTED
from e6_decision import nested

torch.set_num_threads(2)


def build_inputs(D, mask):
    df = D.df[mask].reset_index(drop=True); X = D.X_all[mask].reset_index(drop=True)
    RA, RB = [], []
    for a_col, b_col, _ in D.PAIRS:
        RA.append(np.log1p(df[a_col].astype(float).clip(lower=0).fillna(0)).to_numpy())
        RB.append(np.log1p(df[b_col].astype(float).clip(lower=0).fillna(0)).to_numpy())
    RA.append((df["a_primary_language"] == df["prompt_primary_language"]).astype(float).to_numpy())
    RB.append((df["b_primary_language"] == df["prompt_primary_language"]).astype(float).to_numpy())
    RA, RB = np.stack(RA, 1), np.stack(RB, 1)
    ctx_cols = [c for c in D.CTX_COLS if c not in SHIFTED] + ["ab_same_language", "ab_same_script"]
    C = X[ctx_cols].to_numpy(float)
    return RA.astype("float32"), RB.astype("float32"), C.astype("float32")


def mlp(i, h, o, depth=1):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(0.1)]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class Structured(nn.Module):
    def __init__(self, dr, dc, variant, H=64):
        super().__init__(); self.v = variant
        self.enc = nn.Sequential(nn.Linear(dr + dc, H), nn.GELU(), nn.Dropout(0.1), nn.Linear(H, H), nn.GELU())
        self.u = nn.Linear(H, 1, bias=False); self.q = nn.Linear(H, 1)
        self.bb = mlp(dc + 3 + H, 32, 1)
        nin = {"full": dc + 1 + 2 * H, "ctx_only": dc + H, "closeness_only": 1 + H}[variant]
        self.nu = mlp(nin, 32, 1)

    def forward(self, ra, rb, c):
        ha = self.enc(torch.cat([ra, c], 1)); hb = self.enc(torch.cat([rb, c], 1))
        d = (self.u(ha) - self.u(hb)).squeeze(1); qa, qb = self.q(ha).squeeze(1), self.q(hb).squeeze(1)
        bb_logit = self.bb(torch.cat([c, (qa + qb)[:, None], torch.maximum(qa, qb)[:, None],
                                      torch.minimum(qa, qb)[:, None], ha + hb], 1)).squeeze(1)
        ad, s, ab = d.abs()[:, None], ha + hb, (ha - hb).abs()
        nin = {"full": [c, ad, s, ab], "ctx_only": [c, s], "closeness_only": [ad, ab]}[self.v]
        nu = self.nu(torch.cat(nin, 1)).squeeze(1)
        rest = torch.log_softmax(torch.stack([d / 2, -d / 2, nu], 1), 1)
        lp_bb = nn.functional.logsigmoid(bb_logit); lp_nbb = nn.functional.logsigmoid(-bb_logit)
        return torch.cat([rest + lp_nbb[:, None], lp_bb[:, None]], 1)       # log-probs [A, B, tie, bb]


def fit_predict(RA, RB, C, y, g, tr, te, variant, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(tr, y[tr], g[tr]))
    ia, ib = tr[a], tr[b]
    R = np.r_[RA[ia], RB[ia]]; mr, sr = R.mean(0), R.std(0) + 1e-6          # pooled A/B scaling keeps symmetry
    mc, sc = C[ia].mean(0), C[ia].std(0) + 1e-6
    T = lambda Z, m, s, i: torch.tensor((Z[i] - m) / s)
    tra = (T(RA, mr, sr, ia), T(RB, mr, sr, ia), T(C, mc, sc, ia), torch.tensor(y[ia]))
    va = (T(RA, mr, sr, ib), T(RB, mr, sr, ib), T(C, mc, sc, ib), torch.tensor(y[ib]))
    model = Structured(RA.shape[1], C.shape[1], variant)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, bad = 1e9, None, 0
    n = len(ia)
    for ep in range(60):
        model.train(); perm = torch.randperm(n)
        for k in range(0, n, 512):
            j = perm[k:k + 512]
            # random swap augmentation keeps training balanced w.r.t. position (model is equivariant anyway)
            lp = model(tra[0][j], tra[1][j], tra[2][j])
            loss = nn.functional.nll_loss(lp, tra[3][j]); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.nll_loss(model(*va[:3]), va[3]).item()
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        P = model(T(RA, mr, sr, te), T(RB, mr, sr, te), T(C, mc, sc, te)).exp().numpy()
        Ps = model(T(RB, mr, sr, te), T(RA, mr, sr, te), T(C, mc, sc, te)).exp().numpy()
    inv = float(np.abs(Ps[:, [1, 0, 2, 3]] - P).max())
    return P, ep + 1, best, inv


if __name__ == "__main__":
    D = Data(sys.argv[1]); X, y, g = D.train(); folds = make_folds(y, g)
    RA, RB, C = build_inputs(D, D.is_train)
    if sys.argv[2] == "--report":
        ref = np.load(os.path.join(RESULTS, "oof_FINAL_ranker.npz"))["P"]
        Ps = {v: np.load(os.path.join(RESULTS, f"oof_e5_{v}.npz"))["P"] for v in ("full", "ctx_only", "closeness_only")
              if os.path.exists(os.path.join(RESULTS, f"oof_e5_{v}.npz"))}
        bs = GroupBootstrap(g, B=300)
        out = {"vs_ranker": compare(y, g, ref, Ps, bs)}
        # variant ablation (tie question)
        from harness import m_ap
        if "full" in Ps:
            out["ablation_vs_full"] = {v: {"d_logloss": bs.diff(m_logloss, y, Ps[v], Ps["full"]),
                                           "d_ap_tie": bs.diff(m_ap(2), y, Ps[v], Ps["full"])} for v in Ps if v != "full"}
            # blend with ranker (log-linear), weight chosen on 4 folds, applied to 5th
            best = min(Ps, key=lambda v: m_logloss(y, Ps[v])); S = Ps[best]
            LR, LS = np.log(np.clip(ref, 1e-12, 1)), np.log(np.clip(S, 1e-12, 1))
            mix = lambda w, i: (lambda Z: Z / Z.sum(1, keepdims=True))(np.exp((1 - w) * LR[i] + w * LS[i]))
            Pb = np.zeros_like(ref); ws = []
            for tr, te in folds:
                w = min(np.linspace(0, 1, 21), key=lambda w: m_logloss(y[tr], mix(w, tr))); Pb[te] = mix(w, te); ws.append(w)
            np.savez_compressed(os.path.join(RESULTS, "oof_e5_blend.npz"), P=Pb)
            out["blend"] = {"member": best, "weights": ws, **compare(y, g, ref, {"ranker+E5 blend": Pb}, bs)[0]}
            pb, _ = nested(Pb, y, folds, "diag"); p0, _ = nested(ref, y, folds, "diag")
            out["blend"]["nested_f1_diff"] = bs.diff(macro_f1, y, pb, p0)
        save_json(out, "e5_report.json"); print(json.dumps(out, indent=1, default=float))
    else:
        for v in sys.argv[2:]:
            P = np.zeros((len(y), K)); meta = []
            for f, (tr, te) in enumerate(folds):
                t0 = time.time(); P[te], ep, vl, inv = fit_predict(RA, RB, C, y, g, tr, te, v, SEED + f)
                meta.append({"epochs": ep, "val_nll": round(vl, 4), "max_swap_violation": inv, "s": round(time.time() - t0)})
                print(v, f, meta[-1], flush=True)
            np.savez_compressed(os.path.join(RESULTS, f"oof_e5_{v}.npz"), P=P, meta=json.dumps(meta))
            print(v, {k: round(x, 4) for k, x in panel(y, P).items() if k in ("log_loss", "macro_auc", "ap_tie", "ap_both_bad", "auc_tie")})
