"""Checks library. Each check returns a verdict {ok, summary, reasons, evidence}; a gate passes only on evidence.

A check is referenced as "name" or "name:arg" (e.g. "parity:export") in stages.py.
"""
import glob
import hashlib
import json
import math
import os
import re
import time

import numpy as np
import pandas as pd

from . import evaluate as E

CHECKS = {}


def check(fn):
    CHECKS[fn.__name__] = fn
    return fn


def verdict(reasons, summary, **evidence):
    return {"ok": not reasons, "summary": summary, "reasons": list(reasons), "evidence": evidence}


def run_check(spec, ref):
    name, _, arg = ref.partition(":")
    try:
        v = CHECKS[name](spec, arg) if arg else CHECKS[name](spec)
    except FileNotFoundError as e:
        v = verdict([f"missing input: {e}"], "input missing")
    except (ValueError, KeyError) as e:
        v = verdict([f"{type(e).__name__}: {e}"], "check could not run")
    return {"check": ref, **v}


# --- stage: frame -----------------------------------------------------------------------------------------------
def _todos(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _todos(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _todos(v, f"{path}[{i}]")
    elif isinstance(node, str) and "TODO" in node:
        yield path


@check
def spec(spec):
    """project.yaml is complete: no TODO left, metrics and budgets defined, policy page exists."""
    r = [f"{p} is still TODO" for p in _todos(spec.d)]
    for key in ("task", "decision", "owner", "constraints.latency_ms.budget", "constraints.latency_protocol",
                "data.splits", "data.main_test_set", "baseline.name"):
        if spec.get(key) is None:
            r.append(f"{key} is not set")
    if not spec.heads:
        r.append("no heads defined")
    for h in spec.heads:
        for k in ("name", "type", "label_col", "pred_col"):
            if k not in h:
                r.append(f"head {h.get('name', '?')}: '{k}' missing")
        if h.get("type") == "binary":
            if h.get("budget") not in ("FRR", "FAR"):
                r.append(f"head {h.get('name')}: budget must be FRR or FAR (the error that is held fixed)")
            if not h.get("operating_points"):
                r.append(f"head {h.get('name')}: operating_points missing")
            if not h.get("positive"):
                r.append(f"head {h.get('name')}: say in 'positive' what label 1 means")
        elif h.get("type") not in ("regression", "multiclass"):
            r.append(f"head {h.get('name')}: type must be binary, regression or multiclass")
    pol = spec.path(spec.get("policy_doc", "PROJECT.md"))
    if not pol.exists():
        r.append(f"policy page {pol.name} missing (label policy with an example image per edge case)")
    elif "TODO" in pol.read_text():
        r.append(f"policy page {pol.name} still contains TODO")
    return verdict(r, f"{len(r)} open items in project.yaml", heads=[h.get("name") for h in spec.heads])


# --- stage: inventory -------------------------------------------------------------------------------------------
@check
def inventory(spec):
    """Count rows, files that actually exist, and groups per source x split. Writes reports/data_inventory.md."""
    df = spec.splits()
    c = {k: spec.col(k) for k in ("uid", "path", "group", "split", "source", "label_src")}
    r = [f"column '{c[k]}' missing in splits file" for k in ("uid", "group", "split", "label_src") if c[k] not in df.columns]
    if r:
        return verdict(r, "splits file lacks required columns")
    if c["source"] not in df.columns:
        df[c["source"]] = "all"
    has_path = c["path"] in df.columns
    if has_path:
        root = str(spec.path(spec.get("data.root", "")))
        df["_exists"] = [os.path.exists(os.path.join(root, str(p))) for p in df[c["path"]]]
    g = df.groupby([c["source"], c["split"]], dropna=False)
    t = g.agg(rows=(c["uid"], "size"), groups=(c["group"], "nunique")).reset_index()
    if has_path:
        t["files_existing"] = g["_exists"].sum().to_numpy()
    t["rows_per_group"] = (t.rows / t.groups.clip(lower=1)).round(1)
    src = df.groupby([c["source"], c["split"]], dropna=False)[c["label_src"]].agg(lambda s: ", ".join(f"{k}:{v}" for k, v in s.value_counts(dropna=False).items()))
    t["label_src"] = src.to_numpy()
    out = spec.path("reports/data_inventory.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# Data inventory\n\nWritten by `mlpipe check inventory` from `{spec.get('data.splits')}`. Do not edit.\n\n"
                   + t.to_markdown(index=False) + "\n")
    missing = int((~df["_exists"]).sum()) if has_path else 0
    if has_path and missing / len(df) > spec.get("data.max_missing_frac", 0.0):
        r.append(f"{missing} of {len(df)} listed files do not exist on disk")
    for k in ("group", "label_src"):
        n = int(df[c[k]].isna().sum())
        if n:
            r.append(f"{n} rows have no {c[k]}")
    return verdict(r, f"{len(df)} rows, {df[c['source']].nunique()} sources, {missing} files missing",
                   table=str(out.relative_to(spec.root)), rows=len(df), files_missing=missing,
                   files_checked=bool(has_path))


# --- stage: splits ----------------------------------------------------------------------------------------------
@check
def leakage(spec):
    """No group (subject/session, plus any data.extra_group_cols) and no uid appears in two splits."""
    df, sp, uid = spec.splits(), spec.col("split"), spec.col("uid")
    r, ev = [], {}
    dup = int(df[uid].duplicated().sum())
    if dup:
        r.append(f"{dup} duplicate {uid} values")
    for col in [spec.col("group"), *(spec.get("data.extra_group_cols") or [])]:
        if col not in df.columns:
            r.append(f"column '{col}' missing")
            continue
        n = df.dropna(subset=[col]).groupby(col)[sp].nunique()
        bad = n[n > 1]
        ev[f"{col}_in_two_splits"] = int(len(bad))
        if len(bad):
            r.append(f"{len(bad)} values of '{col}' appear in more than one split, e.g. {list(bad.index[:3])}")
    return verdict(r, "no overlap between splits" if not r else "leak between splits",
                   splits=df[sp].value_counts().to_dict(), **ev)


@check
def labels(spec):
    """Every row has a label source; test labels come only from the allowed sources and none is missing."""
    df, src, sp = spec.splits(), spec.col("label_src"), spec.col("split")
    test = df[df[sp] == spec.get("data.test_split", "test")]
    allowed = spec.get("data.test_label_sources", ["human"])
    r = []
    if not len(test):
        r.append("no test rows")
    bad = test[~test[src].isin(allowed)]
    if len(bad):
        r.append(f"{len(bad)} test rows have label source outside {allowed}: {bad[src].value_counts(dropna=False).to_dict()}")
    for h in spec.heads:
        if h["label_col"] not in df.columns:
            r.append(f"label column '{h['label_col']}' missing")
        elif h is spec.main_head and test[h["label_col"]].isna().any():
            r.append(f"{int(test[h['label_col']].isna().sum())} test rows have no {h['label_col']}")
    return verdict(r, f"{len(test)} test rows, sources {test[src].value_counts(dropna=False).to_dict()}",
                   by_split={k: g[src].value_counts(dropna=False).to_dict() for k, g in df.groupby(sp)})


def test_snapshot(spec):
    df, uid = spec.splits(), spec.col("uid")
    cols = [uid] + [c for c in [spec.col("test_set"), *spec.label_cols()] if c in df.columns]
    t = df[df[spec.col("split")] == spec.get("data.test_split", "test")][cols].sort_values(uid).reset_index(drop=True)
    return t, hashlib.sha256(t.to_csv(index=False).encode()).hexdigest()


@check
def frozen(spec):
    """Test rows (ids, test set, labels) are identical to the frozen snapshot. Any rebuild that changes them fails."""
    fz = spec.read_state("frozen_tests.json")
    if not fz:
        return verdict(["test sets are not frozen yet: a human runs `mlpipe freeze --by NAME --note WHY`"], "not frozen")
    t, h = test_snapshot(spec)
    if h == fz["sha256"]:
        return verdict([], f"{len(t)} test rows match the freeze of {fz['date']}", sha256=h, rows=len(t))
    uid = spec.col("uid")
    old = pd.read_csv(spec.state / "frozen_tests.csv.gz")
    m = old.merge(t, on=uid, how="outer", suffixes=("_old", "_new"), indicator=True)
    both = m[m._merge == "both"]
    changed = {c: int((both[f"{c}_old"].astype(str) != both[f"{c}_new"].astype(str)).sum()) for c in t.columns if c != uid}
    return verdict([f"test rows changed since the freeze of {fz['date']}: removed {int((m._merge == 'left_only').sum())}, "
                    f"added {int((m._merge == 'right_only').sum())}, changed {changed}. "
                    "Undo the change, or re-freeze with a note saying why"], "test sets differ from the freeze", sha256=h)


# --- stage: baseline --------------------------------------------------------------------------------------------
@check
def baseline(spec):
    """The model that runs today has predictions on the frozen test rows and a latency measured the production way."""
    r = []
    b = spec.get("models.baseline")
    if not b:
        return verdict(["models.baseline.test is not set in project.yaml"], "no baseline")
    df, missing = E.frame(spec, spec.get("data.test_split", "test"), spec.path(b["test"]))
    if missing:
        r.append(f"{missing} of {len(df)} test rows have no baseline prediction")
    if spec.get("baseline.latency_ms") is None:
        r.append("baseline.latency_ms is not set (measure it with the protocol in constraints.latency_protocol)")
    return verdict(r, f"baseline covers {len(df) - missing}/{len(df)} test rows", latency_ms=spec.get("baseline.latency_ms"))


# --- stage: experiments -----------------------------------------------------------------------------------------
@check
def noise(spec):
    """The noise floor of the main metric is known before methods are compared."""
    n = spec.read_state("noise.json")
    if not n:
        return verdict(["noise floor unknown: run the same config with 2+ seeds, then `mlpipe noise RUN_A RUN_B`, "
                        "or declare a value with `mlpipe noise --declare X --by NAME --note WHY`"], "no noise floor")
    return verdict([], f"noise floor {n['value']:.4g} ({n['how']})", **n)


@check
def selection(spec):
    """A run is selected on the selection split, and it satisfies the budget it was optimised under."""
    best = spec.read_state("best.json")
    if not best:
        return verdict(["no run selected: `mlpipe select` (top of the leaderboard) or `mlpipe select --run NAME`"], "no selection")
    row = E.selection_row(spec, best["run"])
    r = [] if row["eligible"] else [f"selected run {best['run']} is not eligible: {row['why']}"]
    if row.get("missing_preds"):
        r.append(f"{row['missing_preds']} selection rows have no prediction")
    return verdict(r, f"{best['run']}: {row['metric']} = {row['score']:.4g} on n = {row['n']}", **row)


# --- stage: final -----------------------------------------------------------------------------------------------
@check
def final_table(spec):
    """reports/results/final_table.csv equals a fresh recomputation from the prediction files and current labels."""
    p = spec.path("reports/results/final_table.csv")
    fz = frozen(spec)
    if not fz["ok"]:
        return verdict(fz["reasons"], "test sets not frozen or changed")
    if not p.exists():
        return verdict(["final table missing: run `mlpipe final`"], "no final table")
    t, problems = E.final_table(spec)
    old = pd.read_csv(p)
    r = list(problems)
    if list(old.columns) != list(t.columns) or len(old) != len(t):
        r.append("saved table has a different shape than a recomputation (stale): re-run `mlpipe final`")
    else:
        for c in t.columns:
            if pd.api.types.is_numeric_dtype(t[c]):
                same = np.isclose(old[c].to_numpy(dtype=float), t[c].to_numpy(dtype=float), rtol=1e-9, atol=1e-12, equal_nan=True).all()
            else:
                same = (old[c].astype(str) == t[c].astype(str)).all()
            if not same:
                r.append(f"column {c} differs from a recomputation (stale table or changed labels/preds)")
    return verdict(r, f"{len(t)} rows cross-checked against prediction files", table=str(p.relative_to(spec.root)))


# --- hand-offs: training <-> ONNX <-> package <-> service -------------------------------------------------------
def parity_files(spec, ref_path, other_path, tol, thr=0.5, min_n=200):
    uid = spec.col("uid")
    a, b = pd.read_csv(ref_path), pd.read_csv(other_path)
    cols = [c for c in spec.pred_cols() if c in a.columns and c in b.columns]
    if not cols:
        raise ValueError(f"no shared prediction column among {spec.pred_cols()}")
    m = a.merge(b, on=uid, suffixes=("_ref", "_other"))
    r, ev = [], {"n_ref": len(a), "n_other": len(b), "n_matched": len(m), "tolerance": tol}
    if len(m) < min(min_n, len(a)):
        r.append(f"only {len(m)} items matched by {uid} (need {min(min_n, len(a))})")
    for h in spec.heads:
        c = h["pred_col"]
        if c not in cols:
            continue
        x, y = m[f"{c}_ref"].to_numpy(dtype=float), m[f"{c}_other"].to_numpy(dtype=float)
        nan = int((np.isnan(x) != np.isnan(y)).sum())
        d = float(np.nanmax(np.abs(x - y))) if len(m) else float("nan")
        ev[f"{c}_max_abs_diff"] = d
        if nan:
            r.append(f"{c}: {nan} items are NaN on one side only")
        if not d <= tol:
            r.append(f"{c}: max |diff| {d:.3g} > tolerance {tol:g}")
        if h["type"] == "binary":
            flips = int(((x >= thr) != (y >= thr)).sum())
            ev[f"{c}_flips_at_{thr}"] = flips
            if flips:
                r.append(f"{c}: {flips} decision flips at threshold {thr}")
    return verdict(r, f"{len(m)} items compared, " + ", ".join(f"{k} {v:.3g}" for k, v in ev.items() if k.endswith("diff")), **ev)


@check
def parity(spec, name):
    """Two prediction files of the same items agree: max |diff| within tolerance and 0 decision flips."""
    h = spec.get(f"handoffs.{name}")
    if not h:
        return verdict([f"handoffs.{name} is not set in project.yaml"], "hand-off not configured")
    thr = (spec.read_state("decisions.json") or {}).get("threshold", {}).get("value", h.get("thr", 0.5))
    return parity_files(spec, spec.path(h["ref"]), spec.path(h["other"]), float(h.get("tol", 1e-4)), float(thr), int(h.get("min_n", 200)))


def latency_onnx(path, threads=1, runs=200, warmup=20, core=None):
    """Median and p95 of one forward pass: batch 1, one process, `threads` threads, pinned to one core. No decode."""
    import onnxruntime as ort
    if core is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {core})
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = threads
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    feeds = {}
    for i in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in i.shape]
        feeds[i.name] = np.random.rand(*shape).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, feeds)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        ts.append((time.perf_counter() - t0) * 1e3)
    return {"p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "threads": threads, "runs": runs,
            "protocol": "onnxruntime CPU, batch 1, one process, pinned core, model only (no decode, no preprocessing)"}


@check
def latency(spec):
    """The exported model fits the latency budget, measured the production way."""
    p = spec.path(spec.get("artifacts.onnx", "{runs}/{best}/model.onnx"))
    if not p.exists():
        return verdict([f"exported model missing: {p}"], "no exported model")
    try:
        res = latency_onnx(p, core=spec.get("constraints.pin_core", 0))
    except ImportError:
        return verdict(["onnxruntime is not installed in this environment"], "cannot measure")
    budget = float(spec.get("constraints.latency_ms.hard", spec.get("constraints.latency_ms.budget")))
    r = [] if res["p50_ms"] <= budget else [f"median {res['p50_ms']:.1f} ms is over the budget of {budget:g} ms"]
    return verdict(r, f"median {res['p50_ms']:.1f} ms, p95 {res['p95_ms']:.1f} ms (budget {budget:g} ms)", **res)


# --- decisions and reporting ------------------------------------------------------------------------------------
@check
def decision(spec, key):
    """A human decision (e.g. the threshold) is recorded with who, when and why."""
    d = (spec.read_state("decisions.json") or {}).get(key)
    if not d:
        return verdict([f"'{key}' not decided: a human runs `mlpipe decide {key} VALUE --by NAME --note WHY`"], "not decided")
    return verdict([], f"{key} = {d['value']} (by {d['by']}, {d['date']})", **d)


NUM = re.compile(r"(?<![\w.,/:-])(-?\d+\.\d+|-?\d+(?=\s?%))(\s?%)?(?![\w/:-]|\.\d)")


def _source_numbers(paths):
    vals = []

    def walk(o):
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            vals.append(float(o))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for p in paths:
        if p.endswith(".json"):
            walk(json.loads(open(p).read()))
        elif p.endswith(".csv"):
            vals.extend(pd.read_csv(p).select_dtypes("number").to_numpy(dtype=float).ravel().tolist())
    return np.array([v for v in vals if math.isfinite(v)])


@check
def numbers(spec):
    """Every decimal or percentage in the report documents can be found in a result file (after rounding)."""
    docs = [str(spec.path(d)) for d in spec.get("reports.docs") or []]
    srcs = sorted({p for g in (spec.get("reports.sources") or ["reports/results/*.csv", "reports/results/*.json"])
                   for p in glob.glob(str(spec.path(g)))})
    if not docs:
        return verdict(["reports.docs is empty in project.yaml"], "no documents listed")
    vals = _source_numbers(srcs)
    allow = {str(x) for x in spec.get("reports.allow_numbers") or []}
    untraced, n = [], 0
    for d in docs:
        if not os.path.exists(d):
            untraced.append(f"{os.path.basename(d)}: file missing")
            continue
        for ln, line in enumerate(open(d), 1):
            if "nocheck" in line:
                continue
            for m in NUM.finditer(line):
                tok = m.group(1)
                n += 1
                if tok in allow:
                    continue
                x, dec = float(tok), len(tok.split(".")[1]) if "." in tok else 0
                half = 0.5 * 10 ** -dec + 1e-12
                if not len(vals) or not ((np.abs(vals - x) <= half) | (np.abs(vals * 100 - x) <= half)).any():
                    untraced.append(f"{os.path.basename(d)}:{ln}: {m.group(0).strip()}")
    return verdict([f"{len(untraced)} numbers have no source: " + "; ".join(untraced[:15])] if untraced else [],
                   f"{n} numbers in {len(docs)} documents checked against {len(srcs)} result files",
                   sources=[os.path.relpath(s, spec.root) for s in srcs], untraced=untraced)
