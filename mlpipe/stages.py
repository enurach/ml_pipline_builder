"""The pipeline as a state machine: ordered stages, each with evidence checks and (sometimes) a human gate.

Status of a stage:
  todo         checks never ran
  failed       a check failed (reasons are stored)
  needs human  checks pass, the human gate is not approved yet
  passed       checks pass and the gate (if any) is approved
  skipped      a human skipped it with a written reason
A stage can only be run or approved when every earlier stage is passed or skipped.
"""
from .checks import run_check
from .spec import now

# id, title, checks, human gate (None = the agent may pass it alone), command key in project.yaml `commands`
STAGES = [
    ("frame",       "Frame the problem",            ["spec"],
     "Owner signs off the task, label policy (with example images), metric direction and budgets"),
    ("inventory",   "Data inventory",               ["inventory"],
     "Confirm which sources are production-like and which one is the main target"),
    ("splits",      "Splits, labels, leakage",      ["leakage", "labels", "frozen"],
     "Test sets are frozen (`mlpipe freeze`) and the label sources are accepted"),
    ("input",       "Input pipeline and cache",     ["parity:input"], None),
    ("baseline",    "Baseline on frozen tests",     ["baseline"], None),
    ("experiments", "Training and selection",       ["noise", "selection"],
     "Search space and GPU budget were approved, and the selected run is accepted"),
    ("final",       "Final evaluation",             ["final_table"], None),
    ("export",      "Export and equivalence",       ["parity:export", "latency"], None),
    ("package",     "Deployment package",           ["parity:package"], None),
    ("service",     "Service integration",          ["parity:service"],
     "Service is deployed; load numbers are measured on the deployed service"),
    ("threshold",   "Threshold decision",           ["decision:threshold"],
     "Owner picks the threshold with a stated budget"),
    ("report",      "Reporting",                    ["numbers"],
     "Wording and what is shown externally are reviewed"),
]
IDS = [s[0] for s in STAGES]

# What to do in each stage (shown by `mlpipe help <stage>`)
TODO = {
    "frame": "Fill project.yaml and PROJECT.md: task in one sentence, label policy with an example image per edge case, "
             "what label 1 means, which error is held at a budget and at what level, latency limit and how it is measured, "
             "baseline, who picks the threshold. Agree the result table format now.",
    "inventory": "Build the first data/splits.csv: one row per item with id, path, subject/session, source, label, label "
                 "source. The check counts files that exist on disk and writes reports/data_inventory.md.",
    "splits": "Split by subject/session, never by image. Keep one validation split for choosing models. Humans label every "
              "test item, blind to any model. Then a human runs `mlpipe freeze`.",
    "input": "Fix box -> crop -> resize once and build one crop cache. Write two prediction files for the same items (from "
             "cached crops and from original photos) and set them in project.yaml: handoffs.input. "
             "Also send a dummy model through the real service now.",
    "baseline": "Run what is in production today on the frozen test rows (project.yaml: models.baseline.test) and measure "
                "its latency with the protocol in constraints.latency_protocol (baseline.latency_ms).",
    "experiments": "Write scripts/train.py (contract: PIPELINE.md). Run a seed repeat and `mlpipe noise A B`. Sweep input "
                   "size, model size, epochs first; then data; tricks last. Jobs go in queue.tsv (name, args, reason) and "
                   "run with `mlpipe queue run`. Compare with `mlpipe rank`; a human runs `mlpipe select`.",
    "final": "Run `mlpipe final` once: selected run and baseline on the frozen test sets, with counts and 95 % intervals.",
    "export": "Export to ONNX ({runs}/{best}/model.onnx) and write its predictions on the test rows "
              "(preds_test_onnx.csv). The check needs 0 decision flips and latency inside the limit.",
    "package": "Build the zip (model, minimal inference code, input contract, self-test). Unzip into an empty folder, run "
               "it on the test photos, and write preds_test_package.csv.",
    "service": "Send the same photos through the deployed service and save its scores (preds_service.csv). Run the load "
               "test and the input-sensitivity test (shifted box, colour order).",
    "threshold": "The owner picks the threshold from the trade-off table with a stated budget: "
                 "`mlpipe decide threshold VALUE --by NAME --note WHY`. Then re-check final, export, package, service.",
    "report": "Build the report from reports/results/ only and list the documents in project.yaml: reports.docs.",
}


def stage(sid):
    for s in STAGES:
        if s[0] == sid:
            return dict(zip(("id", "title", "checks", "gate"), s))
    raise SystemExit(f"unknown stage '{sid}'. Stages: {', '.join(IDS)}")


def load(spec, sid):
    return spec.read_state(f"stages/{sid}.json") or {"stage": sid}


def status(spec, sid):
    st, s = load(spec, sid), stage(sid)
    if st.get("skipped"):
        return "skipped"
    if "checks" not in st:
        return "todo"
    if not all(c["ok"] for c in st["checks"]):
        return "failed"
    if s["gate"] and not st.get("approved"):
        return "needs human"
    return "passed"


def blockers(spec, sid):
    return [p for p in IDS[:IDS.index(sid)] if status(spec, p) not in ("passed", "skipped")]


def run_checks(spec, sid):
    """Run the stage's checks and store the verdicts. A failing re-check withdraws an earlier approval."""
    s, st = stage(sid), load(spec, sid)
    st["checks"] = [run_check(spec, c) for c in s["checks"]]
    st["checked"] = now()
    if st.get("approved") and not all(c["ok"] for c in st["checks"]):
        st["approval_withdrawn"] = st.pop("approved")
    st.pop("skipped", None)
    spec.write_state(f"stages/{sid}.json", st)
    return st


def approve(spec, sid, by, note):
    s = stage(sid)
    if not s["gate"]:
        raise SystemExit(f"stage '{sid}' has no human gate; it passes on its checks alone")
    if blockers(spec, sid):
        raise SystemExit(f"cannot approve '{sid}': earlier stages are open: {', '.join(blockers(spec, sid))}")
    st = run_checks(spec, sid)                                # approve only on fresh evidence
    bad = [c for c in st["checks"] if not c["ok"]]
    if bad:
        raise SystemExit(f"cannot approve '{sid}': checks fail: " + "; ".join(r for c in bad for r in c["reasons"]))
    st["approved"] = {"by": by, "date": now(), "note": note}
    spec.write_state(f"stages/{sid}.json", st)
    spec.log_decision(f"stage '{sid}' approved: {note}", by)


def skip(spec, sid, by, reason):
    st = load(spec, sid)
    st["skipped"] = {"by": by, "date": now(), "reason": reason}
    spec.write_state(f"stages/{sid}.json", st)
    spec.log_decision(f"stage '{sid}' skipped: {reason}", by)
