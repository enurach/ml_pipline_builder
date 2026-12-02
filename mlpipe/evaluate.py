"""Leaderboard on the selection split (never reads test) and the final table on the frozen test sets."""
import math

import numpy as np
import pandas as pd

from . import metrics as M
from .spec import now


def frame(spec, split, preds_path):
    """Rows of one split joined with predictions by uid. Returns (df, number of rows without a prediction)."""
    uid, s = spec.col("uid"), spec.splits()
    s = s[s[spec.col("split")] == split]
    p = pd.read_csv(preds_path)
    cols = [c for c in spec.pred_cols() if c in p.columns]
    if uid not in p.columns or not cols:
        raise ValueError(f"{preds_path}: needs column '{uid}' and at least one of {spec.pred_cols()}")
    if p[uid].duplicated().any():
        raise ValueError(f"{preds_path}: duplicate {uid} values")
    df = s.merge(p[[uid] + cols], on=uid, how="left")
    return df, int(df[cols[0]].isna().sum())


def _binary_xy(df, h):
    d = df[df[h["label_col"]].isin([0, 1]) & df[h["pred_col"]].notna()]
    return d, d[h["label_col"]].to_numpy().astype(int), d[h["pred_col"]].to_numpy(dtype=float)


def _other(budget):
    return "FAR" if budget == "FRR" else "FRR"


def score_name(h):
    if h["type"] == "binary":
        return f"{_other(h['budget'])}@{h['budget']}<={h['operating_points'][0]:.2%}"
    return "MAE" if h["type"] == "regression" else "error"


def selection_row(spec, run):
    """One leaderboard row: main metric under the budget, measured on the selection split only."""
    h, split = spec.main_head, spec.get("data.selection_split", "val")
    df, missing = frame(spec, split, spec.run_preds(run, split))
    row = {"run": run, "metric": score_name(h), "missing_preds": missing}
    if h["type"] == "binary":
        d, y, s = _binary_xy(df, h)
        b, budget = h["operating_points"][0], h["budget"]
        op = M.op_split_half(y, s, d[spec.col("group")].to_numpy(), budget, b)
        a = M.auc(y, s)
        lo = op[f"{budget}_lo"]
        slack, min_auc = spec.get("selection.budget_slack", 2.0), spec.get("selection.min_auc", 0.6)
        why = []
        if not (a >= min_auc):
            why.append(f"AUC {a:.3f} < {min_auc}")
        if not (op[budget] <= slack * b or lo <= b):
            why.append(f"measured {budget} {op[budget]:.2%} breaks the {b:.2%} budget")
        row.update(n=len(d), score=op[_other(budget)], budget_err=op[budget], auc=a, thr=op["thr"],
                   eligible=not why, why="; ".join(why))
    else:
        d = df[df[h["label_col"]].notna() & df[h["pred_col"]].notna()]
        if h["type"] == "regression":
            score = float(np.abs(d[h["label_col"]] - d[h["pred_col"]]).mean()) if len(d) else float("nan")
        else:
            score = M.multiclass(d[h["label_col"]], d[h["pred_col"]])["error"]
        ok = math.isfinite(score)
        row.update(n=len(d), score=score, eligible=ok, why="" if ok else "metric is not finite")
    for o in spec.heads:                                       # secondary heads, for information
        if o is h or o["pred_col"] not in df.columns:
            continue
        d = df[df[o["label_col"]].notna() & df[o["pred_col"]].notna()]
        if o["type"] == "regression":
            row[f"{o['name']}_MAE"] = float(np.abs(d[o["label_col"]] - d[o["pred_col"]]).mean())
        elif o["type"] == "binary":
            _, y, s = _binary_xy(df, o)
            row[f"{o['name']}_auc"] = M.auc(y, s)
        else:
            row[f"{o['name']}_error"] = M.multiclass(d[o["label_col"]], d[o["pred_col"]])["error"]
    return row


def rank(spec, write=True):
    """Leaderboard of all finished runs. Eligible runs first, then by the main metric (lower is better)."""
    split = spec.get("data.selection_split", "val")
    rows = []
    for d in sorted(spec.runs_dir.glob("*/")):
        if spec.run_preds(d.name, split).exists():
            try:
                rows.append(selection_row(spec, d.name))
            except Exception as e:  # a broken run must not hide the others
                rows.append({"run": d.name, "eligible": False, "why": f"error: {e}", "score": float("nan")})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    t = t.sort_values(["eligible", "score"], ascending=[False, True], na_position="last").reset_index(drop=True)
    noise = (spec.read_state("noise.json") or {}).get("value")
    best = t.score[0] if bool(t.eligible[0]) else float("nan")

    def verdict(r):
        if not r.eligible:
            return "not eligible"
        if r.name == 0:
            return "best"
        if noise is None:
            return "noise floor not measured"
        return "within noise of best" if r.score - best <= noise else "worse"

    t["vs_best"] = t.apply(verdict, axis=1)
    if write:
        spec.runs_dir.mkdir(parents=True, exist_ok=True)
        t.to_csv(spec.runs_dir / "leaderboard.csv", index=False)
    return t


def journal(spec, run, reason="", args=""):
    """Append the fixed paragraph for a finished job to JOURNAL.md."""
    t = rank(spec)
    r = t[t.run == run]
    p = spec.root / "JOURNAL.md"
    if not p.exists():
        p.write_text("# Journal\n\nOne paragraph per finished job, written by `mlpipe queue`. Selection split only.\n")
    with p.open("a") as f:
        f.write(f"\n## {now()} — {run}\n- why: {reason or 'n/a'}\n- args: `{args}`\n")
        if len(r):
            r = r.iloc[0]
            extra = ", ".join(f"{c} {r[c]:.4g}" for c in t.columns if c.endswith(("_MAE", "_auc", "_error")) and pd.notna(r[c]))
            f.write(f"- result: {r.metric} = {r.score:.4g} (n {r.n}){', ' + extra if extra else ''}\n"
                    f"- verdict: {r.vs_best}{' — ' + r.why if r.why else ''} (rank {r.name + 1} of {len(t)})\n")
        else:
            f.write("- result: no predictions on the selection split\n")


def _models(spec):
    out = {}
    best = spec.read_state("best.json")
    if best:
        out[f"best ({best['run']})"] = {"test": str(spec.run_preds(best["run"], spec.get("data.test_split", "test"))),
                                        "val": str(spec.run_preds(best["run"], spec.get("data.selection_split", "val")))}
    for name, m in (spec.get("models") or {}).items():
        out[name] = {"test": str(spec.path(m["test"])), "val": str(spec.path(m["val"])) if m.get("val") else None}
    return out


def final_table(spec):
    """Every model x test set x head x operating point. Returns (table, problems)."""
    proto = spec.get("evaluation.threshold_protocol", "split_half")
    fixed = (spec.read_state("decisions.json") or {}).get("threshold", {}).get("value")
    ts_col, grp = spec.col("test_set"), spec.col("group")
    rows, problems = [], []
    for name, m in _models(spec).items():
        df, missing = frame(spec, spec.get("data.test_split", "test"), m["test"])
        if missing:
            problems.append(f"{name}: {missing} test rows have no prediction")
        val = None
        if proto == "val" and m.get("val"):
            val, _ = frame(spec, spec.get("data.selection_split", "val"), m["val"])
        sets = [("ALL", df)] + [(k, g) for k, g in df.groupby(ts_col)] if ts_col in df.columns else [("ALL", df)]
        for ts, g in sets:
            for h in spec.heads:
                if h["pred_col"] not in g.columns:
                    continue
                base = {"model": name, "test_set": ts, "head": h["name"]}
                if h["type"] == "binary":
                    d, y, s = _binary_xy(g, h)
                    if not len(d):
                        continue
                    a = M.auc(y, s)
                    for b in h["operating_points"]:
                        if val is not None:
                            _, yv, sv = _binary_xy(val, h)
                            op, how = M.op_calibrated(yv, sv, y, s, h["budget"], b), "threshold from val"
                        else:
                            op, how = M.op_split_half(y, s, d[grp].to_numpy(), h["budget"], b), "split-half by group"
                        rows.append({**base, "op": f"{h['budget']}<={b:.2%}", "protocol": how, **op, "auc": a})
                    if fixed is not None and h is spec.main_head:
                        rows.append({**base, "op": f"thr={fixed}", "protocol": "fixed threshold", **M.op_fixed(y, s, float(fixed)), "auc": a})
                else:
                    d = g[g[h["label_col"]].notna() & g[h["pred_col"]].notna()]
                    if not len(d):
                        continue
                    res = M.regression(d[h["label_col"]], d[h["pred_col"]]) if h["type"] == "regression" \
                        else M.multiclass(d[h["label_col"]], d[h["pred_col"]])
                    rows.append({**base, "op": "-", "protocol": "-", **res})
    return pd.DataFrame(rows), problems
