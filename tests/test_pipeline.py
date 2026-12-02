"""End-to-end test on a fake project: the gates must catch the mistakes listed in the playbooks."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mlpipe import checks as C
from mlpipe import evaluate as E
from mlpipe import metrics as M
from mlpipe import stages as S
from mlpipe.cli import main
from mlpipe.spec import Spec

TRAIN = '''
import argparse, numpy as np, pandas as pd, pathlib
ap = argparse.ArgumentParser(); ap.add_argument("--name"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sep", type=float, default=3.0); ap.add_argument("--fail", action="store_true")
a = ap.parse_args()
if a.fail: raise SystemExit(3)
rng = np.random.default_rng(a.seed); s = pd.read_csv("data/splits.csv"); d = pathlib.Path("runs") / a.name
for split in ("val", "test"):
    x = s[s.split == split]
    z = rng.normal(0, 1, len(x)) + a.sep * (x.label.to_numpy() - 0.5)
    pd.DataFrame({"uid": x.uid, "prob": 1 / (1 + np.exp(-z)), "age_pred": x.age + rng.normal(0, 4, len(x))}).to_csv(d / f"preds_{split}.csv", index=False)
'''


def make_project(root, leak=False):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(3000):
        g = f"s{i // 3}"                                        # 3 frames per subject
        split = ["train", "val", "test"][(i // 3) % 3]
        rows.append({"uid": f"u{i}", "subject_id": g, "split": split, "test_set": "PROD" if split == "test" else "",
                     "label": int(rng.random() < 0.3), "age": float(rng.integers(18, 70)),
                     "label_src": "human" if split != "train" else "pseudo", "dataset": f"D{i % 2}"})
    df = pd.DataFrame(rows)
    if leak:
        df.loc[0, "split"] = "test"                             # subject s0 now in train and test
    (root / "data").mkdir(parents=True)
    (root / "scripts").mkdir()
    df.to_csv(root / "data/splits.csv", index=False)
    (root / "scripts/train.py").write_text(TRAIN)
    spec = yaml.safe_load((Path(C.__file__).parent / "templates/project.yaml").read_text())
    spec.update(project="fake", task="decide x", decision="reject", owner="me")
    spec["baseline"] = {"name": "old", "latency_ms": 100}
    spec["constraints"]["latency_ms"] = {"budget": 25, "hard": 100}
    spec["data"]["main_test_set"] = "PROD"
    spec["heads"] = [{"name": "gate", "main": True, "type": "binary", "label_col": "label", "pred_col": "prob",
                      "positive": "has x", "budget": "FRR", "operating_points": [0.05, 0.01]},
                     {"name": "age", "type": "regression", "label_col": "age", "pred_col": "age_pred"}]
    spec["train"]["cmd"] = f"{sys.executable} scripts/train.py --name {{name}} {{args}}"
    spec["train"]["gpu"]["need_free_mb"] = 0
    spec["models"] = {}
    spec["handoffs"]["input"] = {"ref": "a.csv", "other": "b.csv", "tol": 0.01}
    spec["reports"]["docs"] = ["report.md"]
    (root / "project.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    (root / "PROJECT.md").write_text("# policy\nall edge cases count\n")
    return root


def run(root, *args, code=0):
    try:
        main(["--root", str(root), *args])
        rc = 0
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) or e.code is None else 1
    assert (rc or 0) == code, f"mlpipe {' '.join(args)} exited {rc}, expected {code}"


def test_metric_convention():
    y = np.array([1] * 100 + [0] * 1000)
    s = np.concatenate([np.linspace(0.5, 1, 100), np.linspace(0, 0.6, 1000)])
    thr = M.thr_for_budget(y, s, "FRR", 0.01)
    c = M.rates(M.counts(y, s, thr))
    assert c["FRR"] <= 0.01 and c["false_rej"] == 10
    thr = M.thr_for_budget(y, s, "FAR", 0.05)
    assert M.rates(M.counts(y, s, thr))["FAR"] <= 0.05
    assert M.auc(y, s) > 0.95 and abs(M.auc(y, -s) + M.auc(y, s) - 1) < 1e-9
    lo, hi = M.wilson(0, 151)
    assert lo == 0 and 0.02 < hi < 0.03                         # 0 misses of 151 is not "FAR 0 %"


def test_checkpoint_rule_rejects_collapsed_eval():
    evals = [{"step": 1, "FAR": 0.05, "FRR": 0.01}, {"step": 2, "FAR": 0.0, "FRR": 0.995}, {"step": 3, "FAR": 0.03, "FRR": 0.012}]
    best, _ = M.select_best(evals, "FAR", budget_key="FRR", limit=0.02)
    assert best["step"] == 3                                    # not step 2, which flags everything
    best, why = M.select_best(evals, "FAR", budget_key="FRR", limit=0.001)
    assert best["step"] == 3 and "fell back to last" in why


def test_leak_blocks_freeze(tmp_path):
    root = make_project(tmp_path, leak=True)
    run(root, "check", "splits", code=1)
    run(root, "freeze", "--by", "me", "--note", "x", code=1)
    assert not (root / "state/frozen_tests.json").exists()


def test_end_to_end(tmp_path, capsys):
    root = make_project(tmp_path)
    run(root, "check", "frame")
    run(root, "run", "inventory", code=1)                       # earlier gate not approved yet
    run(root, "approve", "frame", "--by", "me", "--note", "policy ok")
    run(root, "run", "inventory")
    run(root, "approve", "inventory", "--by", "me", "--note", "PROD is the target")
    run(root, "check", "splits", code=1)                        # not frozen yet
    run(root, "freeze", "--by", "me", "--note", "first freeze")
    run(root, "approve", "splits", "--by", "me", "--note", "ok")
    spec = Spec(root)
    assert S.status(spec, "splits") == "passed"

    # queue: reason is required; a failing job is marked FAILED and the queue goes on
    q = root / "queue.tsv"
    q.write_text("nofill\t--seed 0\n")
    run(root, "queue", "run", str(q), code=1)
    q.write_text("base_s0\t--seed 0\tbaseline\nbase_s1\t--seed 1\tseed repeat for the noise floor\n"
                 "crash\t--fail\tmust be marked failed\nweak\t--seed 2 --sep 0.0\tcollapsed model\n")
    run(root, "queue", "run", str(q))
    assert (root / "runs/crash/FAILED").exists() and (root / "runs/weak/preds_test.csv").exists()
    assert "base_s1" in (root / "JOURNAL.md").read_text()

    t = E.rank(spec)
    assert t.run[0].startswith("base") and not t[t.run == "weak"].eligible.iloc[0]
    run(root, "select", "--run", "weak", "--by", "me", "--note", "x", code=1)   # collapsed run cannot be selected
    run(root, "check", "experiments", code=1)                   # noise floor unknown
    run(root, "noise", "base_s0", "base_s1")
    run(root, "select", "--by", "me", "--note", "top of leaderboard")
    best = json.loads((root / "state/best.json").read_text())
    assert best["within_noise"]                                 # the seed twin is reported as a tie, not a loss

    # the input stage has no evidence yet -> final stage cannot be approved past it, but `final` itself works
    run(root, "skip", "input", "--by", "me", "--reason", "no cache in the fake project")
    run(root, "skip", "baseline", "--by", "me", "--reason", "no baseline in the fake project")
    run(root, "approve", "experiments", "--by", "me", "--note", "ok")
    run(root, "final")
    run(root, "check", "final")
    assert len((root / "state/test_access.log").read_text().splitlines()) == 1

    # a rebuild that silently changes test labels must fail the pipeline (the --help accident)
    df = pd.read_csv(root / "data/splits.csv")
    backup = df.copy()
    idx = df[df.split == "test"].index[:7]
    df.loc[idx, "label"] = 1 - df.loc[idx, "label"]
    df.to_csv(root / "data/splits.csv", index=False)
    v = C.run_check(spec, "frozen")
    assert not v["ok"] and "'label': 7" in v["reasons"][0]
    run(root, "final", code=1)
    run(root, "check", "final", code=1)
    backup.to_csv(root / "data/splits.csv", index=False)
    run(root, "check", "final")

    # hand-off parity: tiny differences pass, a flipped decision fails
    p = pd.read_csv(root / f"runs/{best['run']}/preds_test.csv")
    q2 = p.copy()
    q2["prob"] += 1e-6
    q2.to_csv(root / f"runs/{best['run']}/preds_test_onnx.csv", index=False)
    assert C.run_check(spec, "parity:export")["ok"]
    i = (p.prob - 0.5).abs().idxmin()
    q2.loc[i, "prob"] = 1 - p.prob[i]
    q2.to_csv(root / f"runs/{best['run']}/preds_test_onnx.csv", index=False)
    v = C.run_check(spec, "parity:export")
    assert not v["ok"] and v["evidence"]["prob_flips_at_0.5"] == 1

    # reporting: a number that is in no result file is refused
    ft = pd.read_csv(root / "reports/results/final_table.csv")
    far = ft[(ft["head"] == "gate") & (ft.test_set == "PROD")].FAR.iloc[0]
    (root / "report.md").write_text(f"Missed share {100 * far:.1f} % on 2026-12-02.\n")
    assert C.run_check(spec, "numbers")["ok"]
    (root / "report.md").write_text(f"Missed share {100 * far + 1.3:.1f} %.\n")
    assert not C.run_check(spec, "numbers")["ok"]

    run(root, "status", "-v")
    out = capsys.readouterr().out
    assert "[x] experiments" in out and "next: export" in out
