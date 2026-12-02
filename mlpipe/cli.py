"""mlpipe command line. Every command has --help and never writes anything when only --help is given."""
import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from . import checks as C
from . import evaluate as E
from . import jobs as J
from . import stages as S
from .spec import SPEC_NAME, Spec, now

MARK = {"passed": "[x]", "skipped": "[-]", "needs human": "[?]", "failed": "[!]", "todo": "[ ]"}


def print_stage(spec, sid, verbose=True):
    s, st = S.stage(sid), S.load(spec, sid)
    status = S.status(spec, sid)
    print(f"{MARK[status]} {sid:12s} {s['title']:28s} {status}")
    if not verbose:
        return
    for c in st.get("checks", []):
        print(f"      {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['summary']}")
        for r in c["reasons"]:
            print(f"           - {r}")
    if st.get("skipped"):
        print(f"      skipped by {st['skipped']['by']}: {st['skipped']['reason']}")
    if status == "needs human":
        print(f"      human gate: {s['gate']}\n      -> mlpipe approve {sid} --by NAME --note \"...\"")
    if st.get("approved"):
        print(f"      approved by {st['approved']['by']} on {st['approved']['date']}: {st['approved']['note']}")


GUIDE = """mlpipe: one gated pipeline for a model project. A stage passes only when its checks pass.

START A PROJECT
  mlpipe init                    create project.yaml, PROJECT.md, queue.tsv, CLAUDE.md (never overwrites)
  fill project.yaml, PROJECT.md  `mlpipe check frame` fails while anything says TODO

DAILY LOOP
  mlpipe status -v               every stage, why it is open, what is next
  mlpipe help <stage>            what to do in that stage and what its checks need
  mlpipe check <stage>           run the stage's checks (exit code 1 if any fails; --json for a verdict)
  mlpipe run <stage>             run the stage's commands from project.yaml, then its checks

HUMAN DECISIONS (recorded with name, date and reason in DECISIONS.md)
  mlpipe approve <stage> --by NAME --note WHY      pass a human gate (refused while checks fail)
  mlpipe freeze --by NAME --note WHY               freeze the test sets; later changes fail the pipeline
  mlpipe select --by NAME --note WHY [--run R]     record the chosen run
  mlpipe decide threshold 0.5 --by NAME --note WHY
  mlpipe skip <stage> --by NAME --reason WHY

EXPERIMENTS
  queue.tsv                      name <TAB> args <TAB> reason   (one change per job, reason required)
  mlpipe queue run --dry-run     show the commands; without --dry-run it runs one job at a time
  mlpipe queue status
  mlpipe noise RUN_A RUN_B       noise floor from a seed repeat
  mlpipe rank                    leaderboard on the validation split (never reads test)
  mlpipe final                   final table on the frozen test sets (every use is logged)

TOOLS
  mlpipe parity A.csv B.csv      two prediction files agree? max difference and decision flips
  mlpipe latency model.onnx      one pinned core, one thread, batch 1: median and p95

STAGES (in order; * = needs a human approval)
%s
Options of a command: mlpipe <command> --help.   Full process: %s
"""


def cmd_help(a):
    if not a.stage:
        rows = "".join(f"  {i:2d}. {s[0]:12s} {s[1]}{' *' if s[3] else ''}\n" for i, s in enumerate(S.STAGES, 1))
        print(GUIDE % (rows, Path(__file__).resolve().parent.parent / "PIPELINE.md"))
        return
    s = S.stage(a.stage)
    print(f"{s['id']} — {s['title']}\n\nWhat to do\n  {S.TODO[s['id']]}\n\nChecks (mlpipe check {s['id']})")
    for c in s["checks"]:
        print(f"  {c}: {(C.CHECKS[c.partition(':')[0]].__doc__ or '').strip()}")
        if c.startswith("parity:"):
            print(f"      files: project.yaml -> handoffs.{c.partition(':')[2]}")
    print(f"\nHuman gate\n  {s['gate'] or 'none: passes on its checks alone'}")
    cmds = None
    try:
        cmds = Spec(a.root).get(f"commands.{s['id']}")
    except SystemExit:
        pass
    if cmds:
        print(f"\nProject commands (mlpipe run {s['id']})\n  " + "\n  ".join([cmds] if isinstance(cmds, str) else cmds))


def cmd_init(a):
    dst, tpl = Path(a.dir).resolve(), Path(__file__).parent / "templates"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(tpl.iterdir()):
        target = dst / f.name
        if target.exists():
            print(f"keep    {target} (already exists)")
        else:
            shutil.copy(f, target)
            print(f"created {target}")
    print(f"\nNext: fill {SPEC_NAME} and PROJECT.md, then `mlpipe check frame`.")


def cmd_status(a):
    spec = Spec(a.root)
    print(f"{spec.get('project', spec.root.name)} — {spec.root}\n")
    for sid in S.IDS:
        print_stage(spec, sid, verbose=a.verbose)
    nxt = next((s for s in S.IDS if S.status(spec, s) not in ("passed", "skipped")), None)
    print(f"\nnext: {nxt + ' (' + S.status(spec, nxt) + ')' if nxt else 'all stages passed'}"
          + ("" if a.verbose else "   (details: mlpipe status -v)"))


def cmd_check(a):
    spec = Spec(a.root)
    ids = S.IDS if a.stage == "all" else [a.stage]
    ok = True
    for sid in ids:
        st = S.run_checks(spec, sid)
        ok &= all(c["ok"] for c in st["checks"])
        if a.json:
            print(json.dumps(st, default=str))
        else:
            print_stage(spec, sid)
    sys.exit(0 if ok else 1)


def cmd_run(a):
    spec = Spec(a.root)
    S.stage(a.stage)
    open_ = S.blockers(spec, a.stage)
    if open_:
        raise SystemExit(f"cannot run '{a.stage}': earlier stages are open: {', '.join(open_)}")
    cmds = spec.get(f"commands.{a.stage}") or []
    cmds = [cmds] if isinstance(cmds, str) else cmds
    for c in cmds:
        c = spec.fmt(c)
        print(f"$ {c}")
        if not a.dry_run:
            rc = subprocess.run(shlex.split(c), cwd=spec.root).returncode
            if rc:
                raise SystemExit(f"command failed with exit {rc}; stage '{a.stage}' not checked")
    if a.dry_run:
        print(f"(dry run) then checks: {', '.join(S.stage(a.stage)['checks'])}")
        return
    st = S.run_checks(spec, a.stage)
    print_stage(spec, a.stage)
    sys.exit(0 if all(c["ok"] for c in st["checks"]) else 1)


def cmd_approve(a):
    spec = Spec(a.root)
    S.approve(spec, a.stage, a.by, a.note)
    print_stage(spec, a.stage)


def cmd_skip(a):
    spec = Spec(a.root)
    S.stage(a.stage)
    S.skip(spec, a.stage, a.by, a.reason)
    print_stage(spec, a.stage)


def cmd_freeze(a):
    spec = Spec(a.root)
    bad = [r for name in ("leakage", "labels") for r in C.run_check(spec, name)["reasons"]]
    if bad:
        raise SystemExit("cannot freeze, the splits fail their checks:\n  " + "\n  ".join(bad))
    t, h = C.test_snapshot(spec)
    old = spec.read_state("frozen_tests.json")
    if old and old["sha256"] == h:
        print(f"already frozen with the same content ({len(t)} rows, {old['date']})")
        return
    by_set = t[spec.col("test_set")].value_counts().to_dict() if spec.col("test_set") in t.columns else {}
    print(f"{'RE-FREEZE' if old else 'freeze'}: {len(t)} test rows {by_set}")
    if a.dry_run:
        return
    spec.state.mkdir(exist_ok=True)
    t.to_csv(spec.state / "frozen_tests.csv.gz", index=False)
    spec.write_state("frozen_tests.json", {"sha256": h, "rows": len(t), "by_test_set": by_set, "date": now(),
                                           "by": a.by, "note": a.note, "previous": (old or {}).get("sha256")})
    spec.log_decision(f"test sets {'re-frozen' if old else 'frozen'} ({len(t)} rows, sha {h[:12]}): {a.note}", a.by)


def cmd_decide(a):
    spec = Spec(a.root)
    d = spec.read_state("decisions.json") or {}
    try:
        value = float(a.value)
    except ValueError:
        value = a.value
    d[a.key] = {"value": value, "by": a.by, "date": now(), "note": a.note}
    spec.write_state("decisions.json", d)
    spec.log_decision(f"{a.key} = {a.value}: {a.note}", a.by)
    print(f"{a.key} = {value} recorded. Re-run the checks that depend on it (final, export, package, service).")


def cmd_noise(a):
    spec = Spec(a.root)
    if a.declare is not None:
        if not (a.by and a.note):
            raise SystemExit("--declare needs --by and --note (why no seed repeat was run)")
        n = {"value": a.declare, "how": f"declared by {a.by}: {a.note}", "date": now()}
    else:
        if len(a.runs) < 2:
            raise SystemExit("give 2+ runs that differ only by seed, or use --declare")
        rows = [E.selection_row(spec, r) for r in a.runs]
        scores = [r["score"] for r in rows]
        n = {"value": max(scores) - min(scores), "how": f"range of {rows[0]['metric']} over seed repeats {', '.join(a.runs)}",
             "scores": dict(zip(a.runs, scores)), "date": now()}
    spec.write_state("noise.json", n)
    spec.log_decision(f"noise floor = {n['value']:.4g} ({n['how']})", a.by or "mlpipe")
    print(f"noise floor {n['value']:.4g} — {n['how']}")


def cmd_rank(a):
    spec = Spec(a.root)
    t = E.rank(spec)
    if not len(t):
        print("no finished runs with predictions on the selection split")
        return
    cols = [c for c in t.columns if c not in ("metric", "why", "missing_preds", "thr")]
    print(f"metric: {t.metric.dropna().iloc[0]} on split '{spec.get('data.selection_split', 'val')}' (lower is better)\n")
    print(t[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))


def cmd_select(a):
    spec = Spec(a.root)
    t = E.rank(spec)
    if not len(t):
        raise SystemExit("no finished runs")
    if a.run and a.run not in set(t.run):
        raise SystemExit(f"run '{a.run}' has no predictions on the selection split")
    row = t[t.run == a.run].iloc[0] if a.run else t.iloc[0]
    if not row.eligible:
        raise SystemExit(f"run '{row.run}' is not eligible: {row.why}")
    ties = t[(t.vs_best == "within noise of best") & (t.run != row.run)].run.tolist()
    spec.write_state("best.json", {"run": row.run, "metric": row.metric, "score": float(row.score), "date": now(),
                                   "by": a.by, "within_noise": ties, "note": a.note})
    spec.log_decision(f"selected run {row.run} ({row.metric} = {row.score:.4g}; within noise: {ties or 'none'}): {a.note}", a.by)
    print(f"selected {row.run}: {row.metric} = {row.score:.4g}" + (f"\nwithin noise of it (not a real difference): {ties}" if ties else ""))


def cmd_final(a):
    spec = Spec(a.root)
    fz = C.run_check(spec, "frozen")
    if not fz["ok"]:
        raise SystemExit("refusing to evaluate on test: " + "; ".join(fz["reasons"]))
    if not spec.read_state("best.json"):
        raise SystemExit("no run selected: `mlpipe select` first (selection happens on the selection split only)")
    t, problems = E.final_table(spec)
    out = spec.path("reports/results/final_table.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    with (spec.state / "test_access.log").open("a") as f:
        f.write(f"{now()} final table, best = {spec.read_state('best.json')['run']}\n")
    n = len((spec.state / "test_access.log").read_text().splitlines())
    show = [c for c in ("model", "test_set", "head", "op", "n_pos", "n_neg", "miss", "FAR", "false_rej", "FRR", "auc", "n", "MAE", "error") if c in t.columns]
    print(t[show].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nwritten {out.relative_to(spec.root)} — test sets evaluated {n} time(s) so far (state/test_access.log)")
    for p in problems:
        print(f"PROBLEM: {p}")
    sys.exit(1 if problems else 0)


def cmd_parity(a):
    spec = Spec(a.root)
    v = C.parity_files(spec, a.ref, a.other, a.tol, a.thr, a.min_n)
    print(json.dumps(v, indent=1))
    sys.exit(0 if v["ok"] else 1)


def cmd_latency(a):
    print(json.dumps(C.latency_onnx(a.model, threads=a.threads, runs=a.runs, core=a.core), indent=1))


def cmd_queue(a):
    spec = Spec(a.root)
    if a.action == "status":
        jobs, errors = J.read_queue(a.file)
        for j in jobs:
            print(f"{J.job_state(spec, j['name']):8s} {j['name']:28s} {j['reason']}")
        for e in errors:
            print(f"ERROR {e}")
        print(f"\nGPU free: {J.gpu_free_mb(spec.get('train.gpu.index', 0))} MB")
    else:
        J.run_queue(spec, a.file, dry_run=a.dry_run, max_jobs=a.max_jobs)


def main(argv=None):
    p = argparse.ArgumentParser(prog="mlpipe", description="Gated ML project pipeline: spec -> data -> train -> ship.")
    p.add_argument("--root", help=f"project folder (default: nearest parent with {SPEC_NAME})")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help):
        sp = sub.add_parser(name, help=help, description=help)
        sp.set_defaults(fn=fn)
        return sp

    def human(sp, note="note"):
        sp.add_argument("--by", required=True, help="name of the human who decides")
        sp.add_argument(f"--{note}", required=True, help="why (goes to DECISIONS.md)")

    sp = add("help", cmd_help, "Instructions: the whole workflow, or one stage (`mlpipe help splits`)")
    sp.add_argument("stage", nargs="?", choices=S.IDS)
    sp = add("init", cmd_init, "Create project.yaml, PROJECT.md and queue.tsv templates (never overwrites)")
    sp.add_argument("dir", nargs="?", default=".")
    sp = add("status", cmd_status, "Show every stage and what is next")
    sp.add_argument("-v", "--verbose", action="store_true")
    sp = add("check", cmd_check, "Run the evidence checks of a stage (or 'all'); exit 1 if any fails")
    sp.add_argument("stage", choices=S.IDS + ["all"])
    sp.add_argument("--json", action="store_true")
    sp = add("run", cmd_run, "Run the stage's commands from project.yaml, then its checks")
    sp.add_argument("stage", choices=S.IDS)
    sp.add_argument("--dry-run", action="store_true")
    sp = add("approve", cmd_approve, "HUMAN: approve a stage's gate (only possible when its checks pass)")
    sp.add_argument("stage", choices=S.IDS)
    human(sp)
    sp = add("skip", cmd_skip, "HUMAN: skip a stage with a written reason")
    sp.add_argument("stage", choices=S.IDS)
    human(sp, "reason")
    sp = add("freeze", cmd_freeze, "HUMAN: freeze the test rows (ids, test set, labels); later changes fail the pipeline")
    human(sp)
    sp.add_argument("--dry-run", action="store_true")
    sp = add("decide", cmd_decide, "HUMAN: record a decision, e.g. `decide threshold 0.5`")
    sp.add_argument("key")
    sp.add_argument("value")
    human(sp)
    sp = add("noise", cmd_noise, "Measure the noise floor from seed repeats (or declare one)")
    sp.add_argument("runs", nargs="*")
    sp.add_argument("--declare", type=float)
    sp.add_argument("--by")
    sp.add_argument("--note")
    add("rank", cmd_rank, "Leaderboard of finished runs on the selection split (never reads test)")
    sp = add("select", cmd_select, "Record the selected run (default: top eligible run of the leaderboard)")
    sp.add_argument("--run")
    human(sp)
    add("final", cmd_final, "Final table on the frozen test sets; every use is logged")
    sp = add("parity", cmd_parity, "Compare two prediction CSVs of the same items: max |diff| and decision flips")
    sp.add_argument("ref")
    sp.add_argument("other")
    sp.add_argument("--tol", type=float, default=1e-4)
    sp.add_argument("--thr", type=float, default=0.5)
    sp.add_argument("--min-n", type=int, default=200)
    sp = add("latency", cmd_latency, "ONNX latency: batch 1, one process, pinned core, median and p95")
    sp.add_argument("model")
    sp.add_argument("--threads", type=int, default=1)
    sp.add_argument("--runs", type=int, default=200)
    sp.add_argument("--core", type=int, default=0)
    sp = add("queue", cmd_queue, "Experiment queue: one job at a time, waits for free GPU memory")
    sp.add_argument("action", choices=["run", "status"])
    sp.add_argument("file", nargs="?", default="queue.tsv")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--max-jobs", type=int)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
