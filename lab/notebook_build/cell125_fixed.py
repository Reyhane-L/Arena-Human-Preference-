# Section 4 research: repeated-label inconsistency, prediction instability, and empirical predictability.
# This cell is diagnostic only: model/scaler fits use training rows; validation is held out by prompt_group.
# No test rows or labels are read. Same prompt/pair labels are an inconsistency proxy, not proven annotation noise:
# different battles can contain different generated responses even when prompt and model identities match.
from sklearn.metrics import roc_auc_score as _ceil_auc, f1_score as _ceil_f1, log_loss as _ceil_ll
from sklearn.preprocessing import StandardScaler as _ceil_Scaler
from sklearn.linear_model import LogisticRegression as _ceil_LogReg

_ceil_ytr = np.asarray(y_train, dtype=int)
_ceil_yva = np.asarray(y_val, dtype=int)
_ceil_gtr = np.asarray(g_train)
_ceil_gva = np.asarray(g_val)
_ceil_train = df.loc[is_train]
_ceil_val = df.loc[is_val]
assert len(_ceil_train) == len(_ceil_ytr) == len(_ceil_gtr)
assert len(_ceil_val) == len(_ceil_yva) == len(_ceil_gva)
assert not (set(_ceil_gtr) & set(_ceil_gva)), "prompt groups must remain disjoint"

# 1) Repeat consistency. First compare repeated prompts; then restrict to the stronger
# repeated prompt × unordered model-pair unit to reduce differences in the comparison itself.
def _ceil_entropy(counts):
    _v = np.asarray(counts, dtype=float)
    _v = _v[_v > 0]
    _p = _v / _v.sum()
    return float(-np.sum(_p * np.log(_p)) / np.log(K)) if len(_p) > 1 else 0.0

_ceil_prompt_rows = []
for _ceil_prompt, _ceil_idx in _ceil_train.groupby("prompt_group", sort=False).indices.items():
    _ceil_n = len(_ceil_idx)
    if _ceil_n < 2:
        continue
    _ceil_counts = np.bincount(_ceil_ytr[np.asarray(_ceil_idx)], minlength=K)
    _ceil_prompt_rows.append({"prompt_group": _ceil_prompt, "n_battles": _ceil_n,
        "label entropy / log(4)": _ceil_entropy(_ceil_counts),
        "majority-label consistency": float(_ceil_counts.max() / _ceil_n),
        "tie present": bool(_ceil_counts[2] > 0), "both_bad present": bool(_ceil_counts[3] > 0)})
_ceil_prompt_table = pd.DataFrame(_ceil_prompt_rows)
display(Markdown("### Repeated-prompt outcome consistency (training only; descriptive)"))
if len(_ceil_prompt_table):
    _ceil_prompt_summary = pd.DataFrame([
        {"subset": "all repeated prompts", "prompt groups": len(_ceil_prompt_table),
         "mean normalized label entropy": _ceil_prompt_table["label entropy / log(4)"].mean(),
         "mean majority-label consistency": _ceil_prompt_table["majority-label consistency"].mean()},
        {"subset": "prompts with tie observed", "prompt groups": int(_ceil_prompt_table["tie present"].sum()),
         "mean normalized label entropy": _ceil_prompt_table.loc[_ceil_prompt_table["tie present"], "label entropy / log(4)"].mean(),
         "mean majority-label consistency": _ceil_prompt_table.loc[_ceil_prompt_table["tie present"], "majority-label consistency"].mean()},
        {"subset": "prompts with both_bad observed", "prompt groups": int(_ceil_prompt_table["both_bad present"].sum()),
         "mean normalized label entropy": _ceil_prompt_table.loc[_ceil_prompt_table["both_bad present"], "label entropy / log(4)"].mean(),
         "mean majority-label consistency": _ceil_prompt_table.loc[_ceil_prompt_table["both_bad present"], "majority-label consistency"].mean()},
    ])
    display(_ceil_prompt_summary.round(4))
else:
    print("No repeated prompt groups in training; prompt-level label inconsistency cannot be estimated.")

_ceil_pair_frame = _ceil_train[["prompt_group", "model_a", "model_b"]].copy()
_ceil_pair_frame["unordered_pair"] = [tuple(sorted((str(a), str(b)))) for a, b in zip(
    _ceil_pair_frame["model_a"], _ceil_pair_frame["model_b"])]
_ceil_pair_frame["label"] = _ceil_ytr
_ceil_pair_groups = _ceil_pair_frame.groupby(["prompt_group", "unordered_pair"], sort=False)
_ceil_pair_rows = []
for (_ceil_prompt, _ceil_pair), _ceil_g in _ceil_pair_groups:
    if len(_ceil_g) < 2:
        continue
    _ceil_counts = np.bincount(_ceil_g["label"].to_numpy(int), minlength=K)
    _ceil_pair_rows.append({"prompt_group": _ceil_prompt, "n_battles": len(_ceil_g),
        "normalized label entropy": _ceil_entropy(_ceil_counts),
        "majority-label consistency": float(_ceil_counts.max() / len(_ceil_g)),
        "discordant labels": bool(np.count_nonzero(_ceil_counts) > 1),
        **{f"n_{LABELS[_ceil_c]}": int(_ceil_counts[_ceil_c]) for _ceil_c in range(K)}})
_ceil_pair_table = pd.DataFrame(_ceil_pair_rows)
if len(_ceil_pair_table):
    _ceil_pair_summary = [{"subset": "all repeated prompt × pair strata", "strata": len(_ceil_pair_table),
        "prompt groups": _ceil_pair_table["prompt_group"].nunique(),
        "discordant-stratum %": 100 * _ceil_pair_table["discordant labels"].mean(),
        "mean majority-label consistency": _ceil_pair_table["majority-label consistency"].mean(),
        "mean normalized entropy": _ceil_pair_table["normalized label entropy"].mean()}]
    for _ceil_c in (2, 3):
        _ceil_subset = _ceil_pair_table[_ceil_pair_table[f"n_{LABELS[_ceil_c]}"] > 0]
        _ceil_pair_summary.append({"subset": f"strata containing {LABELS[_ceil_c]}",
            "strata": len(_ceil_subset), "prompt groups": _ceil_subset["prompt_group"].nunique(),
            "discordant-stratum %": 100 * _ceil_subset["discordant labels"].mean(),
            "mean majority-label consistency": _ceil_subset["majority-label consistency"].mean(),
            "mean normalized entropy": _ceil_subset["normalized label entropy"].mean()})
    display(Markdown("**Repeated prompt × unordered model-pair outcomes (training only)**"))
    display(pd.DataFrame(_ceil_pair_summary).set_index("subset").round(4))
    # Prompt-cluster bootstrap for the share of repeated pair strata with multiple labels.
    _ceil_by_prompt = {g: d["discordant labels"].to_numpy(float)
                       for g, d in _ceil_pair_table.groupby("prompt_group", sort=False)}
    _ceil_prompt_ids = np.asarray(list(_ceil_by_prompt), dtype=object)
    _ceil_rng = np.random.default_rng(SEED + 410)
    _ceil_boot = []
    for _ in range(500):
        _ceil_draw = _ceil_rng.choice(len(_ceil_prompt_ids), len(_ceil_prompt_ids), replace=True)
        _ceil_vals = np.concatenate([_ceil_by_prompt[_ceil_prompt_ids[j]] for j in _ceil_draw])
        _ceil_boot.append(float(_ceil_vals.mean()))
    _ceil_ci = np.percentile(_ceil_boot, [2.5, 97.5])
    print(f"Repeated prompt×pair discordance: {_ceil_pair_table['discordant labels'].mean():.3f}; "
          f"prompt-cluster bootstrap 95% CI [{_ceil_ci[0]:.3f}, {_ceil_ci[1]:.3f}] (B=500).")
else:
    print("No repeated prompt×unordered-model-pair strata in training; repeat-level inconsistency cannot be estimated.")

# 2) Feature-based predictability and prediction consistency. Compare the existing HGB baseline,
# two fixed-seed refits, and a train-standardized multinomial logistic model. No model is selected on test.
_ceil_models = {"HGB existing seed": hgb_full}
_ceil_fit_seconds = {}
for _ceil_seed in (SEED + 1, SEED + 2):
    _ceil_t0 = time.perf_counter()
    _ceil_model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400,
                                                  random_state=_ceil_seed).fit(X_train, _ceil_ytr)
    _ceil_models[f"HGB seed {_ceil_seed}"] = _ceil_model
    _ceil_fit_seconds[f"HGB seed {_ceil_seed}"] = time.perf_counter() - _ceil_t0
_ceil_t0 = time.perf_counter()
_ceil_scaler = _ceil_Scaler().fit(X_train)
_ceil_lr = _ceil_LogReg(C=1.0, max_iter=500, solver="lbfgs", random_state=SEED)
_ceil_lr.fit(_ceil_scaler.transform(X_train), _ceil_ytr)
_ceil_models["multinomial logistic"] = _ceil_lr
_ceil_fit_seconds["multinomial logistic"] = time.perf_counter() - _ceil_t0

_ceil_prob = {"HGB existing seed": np.asarray(P_val_hgb)}
for _ceil_name, _ceil_model in _ceil_models.items():
    if _ceil_name == "HGB existing seed":
        continue
    _ceil_xva = _ceil_scaler.transform(X_val) if _ceil_name == "multinomial logistic" else X_val
    _ceil_prob[_ceil_name] = _ceil_model.predict_proba(_ceil_xva)
_ceil_pred = {name: p.argmax(axis=1) for name, p in _ceil_prob.items()}
_ceil_rows = []
for _ceil_name, _ceil_p in _ceil_prob.items():
    _ceil_hat = _ceil_pred[_ceil_name]
    _ceil_row = {"model": _ceil_name, "accuracy": float(np.mean(_ceil_hat == _ceil_yva)),
        "macro-F1": float(_ceil_f1(_ceil_yva, _ceil_hat, labels=np.arange(K), average="macro", zero_division=0)),
        "macro-AUC": float(macro_auc(_ceil_yva, _ceil_p)),
        "log loss": float(_ceil_ll(_ceil_yva, _ceil_p, labels=np.arange(K))),
        "fit seconds": _ceil_fit_seconds.get(_ceil_name, np.nan)}
    for _ceil_c in (2, 3):
        _ceil_row[f"{LABELS[_ceil_c]} recall"] = float(np.mean(_ceil_hat[_ceil_yva == _ceil_c] == _ceil_c))
        _ceil_row[f"{LABELS[_ceil_c]} AUC"] = float(_ceil_auc(_ceil_yva == _ceil_c, _ceil_p[:, _ceil_c]))
    _ceil_rows.append(_ceil_row)
_ceil_model_table = pd.DataFrame(_ceil_rows).set_index("model")
display(Markdown("### Validation predictability and model/seed sensitivity"))
display(_ceil_model_table.round(4))

_ceil_hgb_names = ["HGB existing seed", f"HGB seed {SEED + 1}", f"HGB seed {SEED + 2}"]
_ceil_hgb_stack = np.stack([_ceil_pred[name] for name in _ceil_hgb_names], axis=1)
_ceil_all_stack = np.stack([_ceil_pred[name] for name in _ceil_pred], axis=1)
_ceil_hgb_agree = (_ceil_hgb_stack == _ceil_hgb_stack[:, :1]).mean(axis=1)
_ceil_all_agree = (_ceil_all_stack == _ceil_all_stack[:, :1]).mean(axis=1)
_ceil_entropy_val = -(np.clip(_ceil_prob["HGB existing seed"], 1e-15, 1) *
                      np.log(np.clip(_ceil_prob["HGB existing seed"], 1e-15, 1))).sum(1) / np.log(K)
_ceil_disagree_rows = []
for _ceil_c in range(K):
    _ceil_m = _ceil_yva == _ceil_c
    _ceil_disagree_rows.append({"true class": LABELS[_ceil_c], "n": int(_ceil_m.sum()),
        "HGB-seed unanimity %": 100 * float(np.mean(_ceil_hgb_agree[_ceil_m] == 1.0)),
        "mean HGB-seed agreement with base": float(_ceil_hgb_agree[_ceil_m].mean()),
        "all-model unanimity %": 100 * float(np.mean(_ceil_all_agree[_ceil_m] == 1.0)),
        "mean normalized HGB entropy": float(_ceil_entropy_val[_ceil_m].mean()),
        "HGB error rate": float(np.mean(_ceil_pred["HGB existing seed"][_ceil_m] != _ceil_yva[_ceil_m]))})
display(Markdown("**Uncertainty and model disagreement by true class (validation)**"))
display(pd.DataFrame(_ceil_disagree_rows).set_index("true class").round(4))

# Prompt-group bootstrap intervals describe validation uncertainty conditional on these fitted models.
_ceil_group_rows = [np.flatnonzero(_ceil_gva == g) for g in np.unique(_ceil_gva)]
_ceil_boot_rng = np.random.default_rng(SEED + 411)
_ceil_ci_rows = []
for _ceil_name, _ceil_hat in _ceil_pred.items():
    _ceil_b_acc, _ceil_b_f1 = [], []
    _ceil_b_recalls = {c: [] for c in range(K)}
    for _ in range(500):
        _ceil_draw = _ceil_boot_rng.integers(0, len(_ceil_group_rows), len(_ceil_group_rows))
        _ceil_idx = np.concatenate([_ceil_group_rows[j] for j in _ceil_draw])
        _ceil_b_acc.append(float(np.mean(_ceil_hat[_ceil_idx] == _ceil_yva[_ceil_idx])))
        _ceil_b_f1.append(float(_ceil_f1(_ceil_yva[_ceil_idx], _ceil_hat[_ceil_idx], labels=np.arange(K),
                                          average="macro", zero_division=0)))
        for _ceil_c in range(K):
            _ceil_cm = _ceil_yva[_ceil_idx] == _ceil_c
            _ceil_b_recalls[_ceil_c].append(float(np.mean(_ceil_hat[_ceil_idx][_ceil_cm] == _ceil_c))
                                               if _ceil_cm.any() else np.nan)
    _ceil_ci_row = {"model": _ceil_name,
        "accuracy 95% group CI": np.percentile(_ceil_b_acc, [2.5, 97.5]).round(4).tolist(),
        "macro-F1 95% group CI": np.percentile(_ceil_b_f1, [2.5, 97.5]).round(4).tolist()}
    for _ceil_c in (2, 3):
        _ceil_finite = np.asarray(_ceil_b_recalls[_ceil_c], float)
        _ceil_finite = _ceil_finite[np.isfinite(_ceil_finite)]
        _ceil_ci_row[f"{LABELS[_ceil_c]} recall 95% group CI"] = (
            np.percentile(_ceil_finite, [2.5, 97.5]).round(4).tolist() if len(_ceil_finite) else [np.nan, np.nan])
    _ceil_ci_rows.append(_ceil_ci_row)
display(pd.DataFrame(_ceil_ci_rows).set_index("model"))

# This repeated-feature agreement is a descriptive empirical proxy, not a population upper bound:
# identical prompts/pairs need not contain the same answer texts or annotation process.
if len(_ceil_pair_table):
    _ceil_rep_rows = []
    for _ceil_c in range(K):
        _ceil_subset = _ceil_pair_table[_ceil_pair_table[f"n_{LABELS[_ceil_c]}"] > 0]
        if len(_ceil_subset):
            _ceil_rep_rows.append({"class": LABELS[_ceil_c], "repeat strata containing class": len(_ceil_subset),
                "class rows / all rows in those strata": int(_ceil_subset[f"n_{LABELS[_ceil_c]}"].sum()),
                "majority consistency in those strata": float(_ceil_subset["majority-label consistency"].mean())})
    display(Markdown("**Repeat-stratum consistency proxy (not an accuracy ceiling)**"))
    display(pd.DataFrame(_ceil_rep_rows).set_index("class").round(4))

# Probability-region diagnostic: entropy quintiles are descriptive bins; no threshold is tuned here.
_ceil_bins = pd.qcut(_ceil_entropy_val, 5, labels=False, duplicates="drop")
_ceil_bin_table = pd.DataFrame({"entropy bin": _ceil_bins, "correct": _ceil_pred["HGB existing seed"] == _ceil_yva,
    "true tie": _ceil_yva == 2, "true both_bad": _ceil_yva == 3,
    "p_tie": _ceil_prob["HGB existing seed"][:, 2], "p_both_bad": _ceil_prob["HGB existing seed"][:, 3]})
_ceil_bin_table = _ceil_bin_table.groupby("entropy bin", observed=True).agg(
    n=("correct", "size"), accuracy=("correct", "mean"), tie_share=("true tie", "mean"),
    both_bad_share=("true both_bad", "mean"), mean_p_tie=("p_tie", "mean"), mean_p_both_bad=("p_both_bad", "mean"))
display(Markdown("**Validation outcomes across HGB entropy bins (descriptive only)**"))
display(_ceil_bin_table.round(4))
_fig, _axes = plt.subplots(1, 2, figsize=(11, 4))
_ceil_bin_table["accuracy"].plot(marker="o", ax=_axes[0], color="#356b9a")
_axes[0].set(title="Accuracy by normalized entropy quintile", xlabel="entropy quintile (low → high)", ylabel="accuracy", ylim=(0, 1)); _axes[0].grid(alpha=.25)
_ceil_bin_table[["tie_share", "both_bad_share"]].plot(marker="o", ax=_axes[1])
_axes[1].set(title="True minority-class share by entropy", xlabel="entropy quintile (low → high)", ylabel="share"); _axes[1].grid(alpha=.25)
_fig.tight_layout(); plt.show()
print("Ceiling assessment: no theoretical or defensible irreducible ceiling is identified. The notebook lacks repeated labels for the same exact battle/answer pair; prompt×model repeat consistency is only a coarse proxy. Validation performance measures these fitted models, not the Bayes-optimal limit. Disagreement and entropy can reflect model weakness, missing features, or label ambiguity.")
