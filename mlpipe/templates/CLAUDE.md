# How to work in this project

This project follows the gated pipeline in `~/Nn/ml_pipeline_builder/PIPELINE.md`, driven by the `mlpipe` command.

## Loop
1. Start every session with `mlpipe status -v`. Work only on the first open stage.
2. Do the work that stage names, then run `mlpipe check <stage>` (`--json` for a machine-readable verdict).
3. A stage is done only when its checks pass. Never say a stage is done without the check output.
4. At a `needs human` stage, stop and ask the user.

## Never do on your own
- `mlpipe approve`, `skip`, `freeze`, `decide`, `select`: these record a human's name. Ask the user to run them, or to tell you the name and note to use.
- Edit anything under `state/`, or `DECISIONS.md`.
- `mlpipe final` more than needed: it evaluates on the test sets and every use is logged.
- Compute any metric on the test split outside `mlpipe final`.

## Rules
- All settings come from `project.yaml`. Do not put metric direction, budgets, split names or column names in scripts.
- Project scripts go in `scripts/`, each with argparse, and `--dry-run` if it writes shared files. Never use `--help` as a smoke test.
- `scripts/train.py` follows the "Training script contract" in PIPELINE.md.
- Experiments go through `queue.tsv` (name, args, reason; one change per job) and `mlpipe queue run`. No filler jobs and no extra seeds without a written reason.
- Compare runs with `mlpipe rank` only. A difference marked "within noise" is not a result.
- Shared GPU: cap memory, one job at a time, stop jobs by PID only (never `pkill -f`).
- Every number in a report comes from `reports/results/`.
- A new lesson about the process becomes a check in `~/Nn/ml_pipeline_builder/mlpipe/checks.py` with a test, not a note here.
