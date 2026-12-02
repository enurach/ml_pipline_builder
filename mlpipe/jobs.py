"""Single-lane experiment queue for a shared GPU.

Queue file (TSV, re-read before every job, so lines can be appended any time):
    name <TAB> args <TAB> reason
The reason is required: every job states what it changes against the baseline and why (no filler jobs).
A job is done when {runs}/<name>/<train.done_file> exists, failed when {runs}/<name>/FAILED exists.
"""
import fcntl
import shlex
import subprocess
import time

from . import evaluate as E
from .spec import now


def read_queue(path):
    jobs, errors = [], []
    for n, line in enumerate(open(path), 1):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) < 3 or not parts[0] or not parts[2]:
            errors.append(f"line {n}: need `name<TAB>args<TAB>reason` (reason is required)")
            continue
        jobs.append({"name": parts[0], "args": parts[1], "reason": parts[2]})
    names = [j["name"] for j in jobs]
    errors += [f"duplicate job name '{n}'" for n in sorted({n for n in names if names.count(n) > 1})]
    return jobs, errors


def job_state(spec, name):
    d = spec.runs_dir / name
    if (d / spec.get("train.done_file", "preds_test.csv")).exists():
        return "done"
    if (d / "FAILED").exists():
        return "failed"
    return "started" if (d / "STARTED").exists() else "todo"


def gpu_free_mb(index=0):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(index)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def command(spec, job):
    tpl = spec.get("train.cmd")
    if not tpl:
        raise SystemExit("project.yaml: train.cmd is not set")
    return shlex.split(tpl.format(name=job["name"], args=job["args"], base_args=spec.get("train.base_args", "")))


def run_queue(spec, path, dry_run=False, max_jobs=None, poll=60):
    log = spec.runs_dir / "queue.log"
    spec.runs_dir.mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)
        if not dry_run:
            with log.open("a") as f:
                f.write(f"{now()} {msg}\n")

    jobs, errors = read_queue(path)
    if errors:
        raise SystemExit("queue file rejected:\n  " + "\n  ".join(errors))
    if dry_run:
        for j in jobs:
            print(f"{job_state(spec, j['name']):8s} {j['name']}: {' '.join(command(spec, j))}\n{'':9s}why: {j['reason']}")
        return

    spec.state.mkdir(exist_ok=True)
    lock = open(spec.state / "queue.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)      # one lane: a second driver exits at once
    except BlockingIOError:
        raise SystemExit("another queue driver is already running for this project")

    need, gpu = spec.get("train.gpu.need_free_mb", 0), spec.get("train.gpu.index", 0)
    oom_wait, oom_max = spec.get("train.gpu.oom_retry_s", 600), spec.get("train.gpu.oom_retries", 3)
    retries, ran = {}, 0
    say(f"queue start ({path})")
    while max_jobs is None or ran < max_jobs:
        jobs, errors = read_queue(path)
        if errors:
            say("queue file has errors, stopping: " + "; ".join(errors))
            break
        job = next((j for j in jobs if job_state(spec, j["name"]) in ("todo", "started")), None)
        if job is None:
            say("queue empty")
            break
        waited = False
        while need and (gpu_free_mb(gpu) or 0) < need:
            if not waited:
                say(f"waiting for {need} MB free GPU memory before {job['name']} (free: {gpu_free_mb(gpu)})")
                waited = True
            time.sleep(poll)
        d = spec.runs_dir / job["name"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "STARTED").write_text(now())
        cmd = command(spec, job)
        say(f"start {job['name']} | {' '.join(cmd)} | why: {job['reason']}")
        t0 = time.time()
        out = spec.runs_dir / f"{job['name']}.out"
        with out.open("w") as f:
            rc = subprocess.run(cmd, cwd=spec.root, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        ran += 1
        say(f"end   {job['name']} exit {rc} ({(time.time() - t0) / 60:.0f} min)")
        tail = out.read_text(errors="replace")[-4000:]
        if rc == 0 and job_state(spec, job["name"]) == "done":
            E.journal(spec, job["name"], job["reason"], job["args"])
            continue
        if "out of memory" in tail.lower() or "OutOfMemoryError" in tail:
            retries[job["name"]] = retries.get(job["name"], 0) + 1
            if retries[job["name"]] <= oom_max:
                say(f"GPU out of memory, retry {retries[job['name']]}/{oom_max} in {oom_wait} s")
                time.sleep(oom_wait)
                continue
        why = "exit 0 but the done file was not written" if rc == 0 else f"exit {rc}"
        (d / "FAILED").write_text(f"{now()} {why}\n" + "\n".join(tail.splitlines()[-5:]) + "\n")
        say(f"FAILED {job['name']}: {why} (see {out.name}; delete {d.name}/FAILED to retry)")
