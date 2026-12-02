"""Project spec (project.yaml) and state directory helpers."""
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

SPEC_NAME = "project.yaml"
DEFAULT_COLS = {"uid": "uid", "path": "path", "group": "group", "split": "split", "test_set": "test_set",
                "label_src": "label_src", "source": "source"}


def find_root(start=None):
    p = Path(start or os.getcwd()).resolve()
    for d in [p, *p.parents]:
        if (d / SPEC_NAME).exists():
            return d
    raise SystemExit(f"no {SPEC_NAME} found in {p} or its parents (run `mlpipe init` or pass --root)")


class Spec:
    def __init__(self, root=None):
        self.root = find_root(root)
        self.d = yaml.safe_load((self.root / SPEC_NAME).read_text()) or {}
        self.state = self.root / "state"

    # --- access -----------------------------------------------------------------------------------------------
    def get(self, dotted, default=None):
        cur = self.d
        for k in dotted.split("."):
            if not isinstance(cur, dict) or k not in cur or cur[k] is None:
                return default
            cur = cur[k]
        return cur

    def path(self, rel):
        return self.root / self.fmt(str(rel))

    def col(self, name):
        return {**DEFAULT_COLS, **(self.get("data.columns") or {})}[name]

    @property
    def heads(self):
        return self.get("heads") or []

    @property
    def main_head(self):
        hs = self.heads
        if not hs:
            raise SystemExit("project.yaml: no heads defined")
        return next((h for h in hs if h.get("main")), hs[0])

    @property
    def runs_dir(self):
        return self.path(self.get("train.runs_dir", "runs"))

    def fmt(self, s):
        """Fill {best} (selected run name) and {runs} (runs dir) in a path or command template."""
        if "{best}" in s:
            best = self.read_state("best.json")
            if not best:
                raise SystemExit("no run selected yet: run `mlpipe select` first")
            s = s.replace("{best}", best["run"])
        return s.replace("{runs}", str(self.get("train.runs_dir", "runs")))

    # --- data -------------------------------------------------------------------------------------------------
    def splits(self):
        p = self.path(self.get("data.splits", "data/splits.csv"))
        if not p.exists():
            raise FileNotFoundError(f"splits file missing: {p}")
        return pd.read_csv(p, low_memory=False)

    def label_cols(self):
        return [h["label_col"] for h in self.heads]

    def pred_cols(self):
        return [h["pred_col"] for h in self.heads]

    def run_preds(self, run, split):
        return self.runs_dir / run / f"preds_{split}.csv"

    # --- state ------------------------------------------------------------------------------------------------
    def read_state(self, name, default=None):
        p = self.state / name
        return json.loads(p.read_text()) if p.exists() else default

    def write_state(self, name, obj):
        p = self.state / name
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1, default=str))
        tmp.replace(p)

    def log_decision(self, text, by):
        """Dated line in DECISIONS.md, so decisions do not get re-argued."""
        p = self.root / "DECISIONS.md"
        if not p.exists():
            p.write_text("# Decisions\n\nWritten by `mlpipe approve / skip / freeze / decide / select / noise`. Do not edit by hand.\n\n")
        with p.open("a") as f:
            f.write(f"- {now()} — {text} (by {by})\n")


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")
