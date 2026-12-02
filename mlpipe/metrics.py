"""Metrics with one fixed convention, so FAR/FRR never flip meaning between projects.

Binary head: label 1 = positive = the condition the gate REJECTS (glasses, watermark, ...).
score = P(positive); an item is flagged (rejected) when score >= thr.
  FAR = positives not flagged (missed)      / positives
  FRR = negatives flagged (wrongly rejected) / negatives
An operating point holds one error at a budget (e.g. FRR <= 1 %) and reports the other.
"""
import hashlib
import math

import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    """95 % Wilson interval for k errors out of n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def auc(y, s):
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def thr_for_budget(y, s, budget, b):
    """Threshold that keeps error `budget` ('FRR' or 'FAR') at or below fraction b on (y, s)."""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    if budget == "FRR":
        neg = np.sort(s[y == 0])[::-1]
        if not len(neg):
            return float("nan")
        k = int(math.floor(b * len(neg)))                      # false rejects allowed
        return float(np.nextafter(neg[k], np.inf)) if k < len(neg) else float("-inf")
    if budget == "FAR":
        pos = np.sort(s[y == 1])
        if not len(pos):
            return float("nan")
        k = int(math.floor(b * len(pos)))                      # misses allowed
        return float(pos[k]) if k < len(pos) else float("inf")
    raise ValueError(f"budget must be FRR or FAR, got {budget!r}")


def counts(y, s, thr):
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    pos, neg = y == 1, y == 0
    return {"n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
            "miss": int((s[pos] < thr).sum()), "false_rej": int((s[neg] >= thr).sum())}


def rates(c):
    """Add FAR/FRR and their intervals to a counts dict."""
    out = dict(c)
    out["FAR"] = c["miss"] / c["n_pos"] if c["n_pos"] else float("nan")
    out["FRR"] = c["false_rej"] / c["n_neg"] if c["n_neg"] else float("nan")
    out["FAR_lo"], out["FAR_hi"] = wilson(c["miss"], c["n_pos"])
    out["FRR_lo"], out["FRR_hi"] = wilson(c["false_rej"], c["n_neg"])
    return out


def half_of(group):
    """Stable 0/1 half for a group id (same on every machine and run)."""
    return int(hashlib.md5(str(group).encode()).hexdigest(), 16) % 2


def op_fixed(y, s, thr):
    return {**rates(counts(y, s, thr)), "thr": float(thr)}


def op_calibrated(y_cal, s_cal, y, s, budget, b):
    """Threshold set on a calibration set, errors measured on another set."""
    thr = thr_for_budget(y_cal, s_cal, budget, b)
    return {**rates(counts(y, s, thr)), "thr": thr}


def op_split_half(y, s, groups, budget, b):
    """Threshold set on one half of the groups and measured on the other, both ways; counts are pooled."""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    h = np.array([half_of(g) for g in groups])
    tot, thrs = {"n_pos": 0, "n_neg": 0, "miss": 0, "false_rej": 0}, []
    for a in (0, 1):
        thr = thr_for_budget(y[h == a], s[h == a], budget, b)
        if math.isnan(thr):
            continue
        thrs.append(thr)
        for k, v in counts(y[h != a], s[h != a], thr).items():
            tot[k] += v
    return {**rates(tot), "thr": float(np.mean(thrs)) if thrs else float("nan")}


def regression(y, p, n_boot=500, seed=0):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    err = np.abs(y - p)
    if not len(err):
        return {"n": 0, "MAE": float("nan"), "MAE_lo": float("nan"), "MAE_hi": float("nan")}
    rng = np.random.default_rng(seed)
    boots = [err[rng.integers(0, len(err), len(err))].mean() for _ in range(n_boot)]
    return {"n": int(len(err)), "MAE": float(err.mean()),
            "MAE_lo": float(np.percentile(boots, 2.5)), "MAE_hi": float(np.percentile(boots, 97.5))}


def multiclass(y, p):
    y, p = np.asarray(y), np.asarray(p)
    wrong = int((y != p).sum())
    lo, hi = wilson(wrong, len(y))
    return {"n": int(len(y)), "error": wrong / len(y) if len(y) else float("nan"), "error_lo": lo, "error_hi": hi}


def select_best(evals, metric, budget_key=None, limit=None, lower_is_better=True):
    """Checkpoint selection that cannot pick a collapsed checkpoint.

    evals: list of dicts in training order, e.g. {"step": 3, "FAR": 0.02, "FRR": 0.008}.
    Only evals with evals[budget_key] <= limit (and a finite metric) are candidates; if none qualifies,
    the last eval is returned. Returns (chosen_eval, reason).
    """
    if not evals:
        raise ValueError("no evals")

    def ok(e):
        m = e.get(metric)
        if m is None or not math.isfinite(m):
            return False
        if budget_key is None:
            return True
        v = e.get(budget_key)
        return v is not None and math.isfinite(v) and v <= limit

    cand = [e for e in evals if ok(e)]
    if not cand:
        return evals[-1], "no eval satisfied the constraint; fell back to last"
    best = (min if lower_is_better else max)(cand, key=lambda e: e[metric])
    return best, f"best {metric} among {len(cand)}/{len(evals)} evals that satisfy the constraint"
