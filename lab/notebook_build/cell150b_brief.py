# Section 5 follow-up: descriptive length effect when the prompt asks for a brief answer.
# The research cell above (pre-declared support rule) declined to fit: only 199 decisive TRAIN battles carry the flag.
# Here train + validation are pooled for a descriptive estimate only (no model identity control; not used for any choice).
# Test rows are excluded. Interval: prompt-cluster bootstrap.
_br_t0 = time.time()
_br_mask = (is_train | is_val) & (y_all < 2)
_br = df.loc[_br_mask]
_br_y = (y_all[_br_mask] == 0).astype(int)                         # 1 = model_a won
_br_g = groups_all[_br_mask]
_br_x = (np.log1p(_br["a_word_count"]) - np.log1p(_br["b_word_count"])).to_numpy()
_br_x = _br_x / _br_x.std()                                       # +1 = A one SD longer than B (log word count)
_br_brief = (_br["prompt_requests_brief"] > 0).to_numpy()


def _br_slope(idx):
    """Log-odds of an A win per +1 SD of A-minus-B length; no intercept keeps the A/B swap symmetry."""
    return LogisticRegression(C=1e6, fit_intercept=False).fit(_br_x[idx, None], _br_y[idx]).coef_[0, 0]


def _br_boot(idx, B, seed=SEED):
    ug, inv = np.unique(_br_g[idx], return_inverse=True)
    members = pd.Series(np.arange(len(idx))).groupby(inv).apply(np.array).to_numpy()
    rng = np.random.default_rng(seed)
    return np.array([_br_slope(idx[np.concatenate(members[rng.integers(0, len(ug), len(ug))])]) for _ in range(B)])


_br_rows, _br_draws = [], {}
for _name, _m, _B in (("prompt requests a brief answer", _br_brief, 500), ("no brief request", ~_br_brief, 100)):
    _idx = np.flatnonzero(_m)
    _b = _br_slope(_idx); _draws = _br_boot(_idx, _B); _br_draws[_name] = _draws
    _br_rows.append({"group": _name, "decisive battles": len(_idx), "prompts": len(np.unique(_br_g[_idx])),
                     "longer answer wins": np.mean((_br_x[_idx] > 0) == (_br_y[_idx] == 1)),
                     "slope per +1 SD": _b, "CI low": np.quantile(_draws, .025), "CI high": np.quantile(_draws, .975),
                     "odds multiplier": np.exp(_b)})
display(pd.DataFrame(_br_rows).set_index("group").round(3))
_br_diff = _br_draws["prompt requests a brief answer"][:100] - _br_draws["no brief request"]
print(f"difference (brief - not brief): {_br_rows[0]['slope per +1 SD'] - _br_rows[1]['slope per +1 SD']:+.3f} "
      f"[{np.quantile(_br_diff, .025):+.3f}, {np.quantile(_br_diff, .975):+.3f}]")
print(f"share of all battles with the flag: {np.mean(df['prompt_requests_brief'] > 0):.4f} | elapsed {time.time() - _br_t0:.0f}s")
