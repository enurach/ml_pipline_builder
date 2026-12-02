# Pipeline: from "we need a model" to a shipped, measured model

One pipeline merged from the glasses and watermark playbooks (both dated 2026-12-02). The playbooks stay as the
history (`docs/playbooks/`); this page is the process, and `mlpipe` (this folder) enforces the parts a script can enforce.

Three ideas carry everything:

1. **A stage passes on evidence, not on a statement.** Every stage has checks that read files and print a verdict.
2. **Humans own five decisions**: label policy and budgets, which data is the target, freezing the test sets,
   accepting the selected run, the threshold. Each is recorded with name, date and reason in `DECISIONS.md`.
3. **The project spec is one file.** Metric direction, budgets, column names, split names and hand-off pairs live in
   `project.yaml`; no script has its own defaults for them.

## Quick start

```bash
pip install -e ~/Nn/ml_pipeline_builder    # once per Python environment (also the training env)
cd ~/Nn/<project>
mlpipe init                      # project.yaml, PROJECT.md, queue.tsv (never overwrites)
mlpipe status -v                 # every stage, why it is open, what is next
mlpipe check <stage>             # run the stage's checks; exit code 1 if any fails
mlpipe run <stage>               # run the stage's project commands (project.yaml: commands), then its checks
mlpipe approve <stage> --by NAME --note "..."     # human gate; refused while the checks fail
```

## Stages

`[agent]` = can pass on its checks alone. `[human]` = also needs `mlpipe approve`. A stage can be run or approved
only when every earlier stage is passed or skipped (`mlpipe skip <stage> --by --reason`).

| # | Stage | What you produce | Checks (evidence) | Gate | Mistake it prevents |
|---|---|---|---|---|---|
| 1 | `frame` | `project.yaml`, `PROJECT.md` (task, label policy with example images, FAR/FRR direction, budgets, latency protocol, baseline, owners) | `spec`: nothing says TODO, every head has a budget and operating points | [human] owner signs off | threshold owner unknown at the end; FAR/FRR read in opposite ways; tables rejected because the format was never agreed |
| 2 | `inventory` | `data/splits.csv` first version | `inventory`: rows, **files that exist on disk**, groups, label sources per source × split → `reports/data_inventory.md` | [human] confirm the target domain | "available" counted from lists (1.31 M listed, 1.11 M on disk) |
| 3 | `splits` | splits by subject/session, label source on every row, test sets | `leakage`: no group or id in two splits · `labels`: test labels only from allowed sources · `frozen`: test rows equal the frozen snapshot | [human] `mlpipe freeze`, then approve | leaked splits (both projects); AI or model-picked labels in the headline test; a rebuild silently changing test labels |
| 4 | `input` | preprocessing chain, crop cache | `parity:input`: predictions from cached crops = predictions from original photos | [agent] | eval reading the wrong cache (FAR 1.3 % reported instead of 2.6 %) |
| 5 | `baseline` | predictions of what runs today on the frozen test rows, its latency | `baseline`: full coverage, latency recorded | [agent] | no fair reference in the final table |
| 6 | `experiments` | runs via `mlpipe queue`, leaderboard, journal | `noise`: noise floor measured or declared · `selection`: chosen run satisfies its budget and is not collapsed | [human] search space, GPU budget, selected run | differences inside noise reported as wins; a collapsed "best" (i45: FRR 99.5 %); filler jobs |
| 7 | `final` | `mlpipe final` → `reports/results/final_table.csv` | `final_table`: saved table equals a fresh recomputation from prediction files and current labels | [agent] | stale tables; numbers computed on wrong labels; tuning on test (every test evaluation is logged) |
| 8 | `export` | ONNX + predictions from it | `parity:export`: max diff ≤ tolerance, 0 flips · `latency`: one pinned core, one thread, batch 1 | [agent] | export differs from training; speed measured the wrong way |
| 9 | `package` | zip with minimal inference code, selftest, predictions made **from a clean unzip** | `parity:package` | [agent] | package works only inside the research repo |
| 10 | `service` | predictions returned by the deployed service; load numbers | `parity:service` | [human] deployment, load test | RGB/BGR or face-box mismatch in the service (FAR 16 %) |
| 11 | `threshold` | trade-off table from stage 7 | `decision:threshold` recorded | [human] owner chooses | threshold still open at delivery |
| 12 | `report` | report documents listed in `project.yaml` | `numbers`: every decimal and percentage is found in a result file | [human] wording, what is shown | a number in a document that no file contains |

## Metric convention (fixed for every project)

Label 1 = positive = the condition the gate rejects. Score = P(positive). Flagged when score ≥ threshold.
**FAR** = positives missed. **FRR** = negatives wrongly flagged. A head holds one of them at a budget
(`budget: FRR`, `operating_points: [0.01, 0.003]`) and reports the other. Thresholds are never set and measured on
the same items: either split-half by group (default) or set on `val` and measured on test. Every rate comes with its
counts and a 95 % interval. Regression heads report MAE with an interval, multiclass heads report error rate.

## Training script contract

`mlpipe` does not contain the training code; each project brings `scripts/train.py`. To plug into the queue,
leaderboard and final table it must:

1. Use argparse. Take `--name`; write only inside `runs/<name>/`.
2. Write `runs/<name>/args.json` with **every** setting, including cache name, crop scale and input size. Evaluation
   and export scripts read these from the run, never from library defaults.
3. Write `preds_val.csv` and `preds_test.csv`: column `uid` + one column per head (`pred_col` in `project.yaml`).
   `preds_test.csv` is written last; its existence means the job is done. The script computes no test metrics.
4. Pick its checkpoint with `mlpipe.select_best(evals, metric, budget_key, limit)`: only evals that satisfy the
   budget are candidates, otherwise the last one is kept.
5. Have `--smoke N` (a few steps) for a quick check after every change to the script.
6. Cap its GPU memory when the GPU is shared.

## Experiment loop

```bash
# queue.tsv:  name <TAB> args <TAB> reason      (reason required; one change per job)
mlpipe queue run queue.tsv --dry-run     # show commands and states
nohup mlpipe queue run queue.tsv &       # one job at a time; waits for free GPU memory; retries on OOM;
                                         # marks FAILED and goes on; writes a JOURNAL.md paragraph per job
mlpipe queue status queue.tsv
mlpipe noise base_s0 base_s1             # noise floor from a seed repeat (or --declare X --by --note)
mlpipe rank                              # leaderboard on the selection split; says "within noise of best"
mlpipe select --by NAME --note "..."     # records the run; ties inside noise are listed, not hidden
mlpipe final                             # test sets; refused if they changed since the freeze
```

## Rules that stay manual (a script cannot check them)

- Change one thing at a time against the current best. Failed ideas stay in the journal with the reason.
- Before stating a cause, run the check that could prove it wrong.
- Shared GPU: memory cap, one job at a time, stop jobs by PID only (never `pkill -f`).
- Scripts that write shared files have argparse and `--dry-run`. `--help` is not a smoke test.
- Labels are changed only through review files that the split builder reads, never by hand.
- External decks: results and protocol only, no model names; a private Q&A file holds the mapping.
- Measure service latency per step (upload, detector, model, queue) before reporting a total.
- Deployment config: quote image tags as strings.

## Not automated yet

| Gap | Where it belongs |
|---|---|
| Near-duplicate search (perceptual hash, augmented copies) | new check in stage 3 |
| Pseudo-label accuracy on a human-labelled sample | new check in stage 3 |
| Review queues and the labelling app | stage 3 and the error-review loop inside stage 6 |
| Input-sensitivity test (box shift, RGB/BGR, JPEG) | stage 10 |
| Service load test (closed loop, burst, Poisson) | stage 10 |
| Idle-GPU watchdog and alert | around `mlpipe queue` (systemd timer) |
| Building the package zip, the PDF and the deck | stages 9 and 12, project scripts under `commands` |
| Planner that proposes the next jobs from the journal | agent on top of `mlpipe rank` + `JOURNAL.md` |

## For an agent driving this

Loop: `mlpipe status -v` → do the work the first open stage names → `mlpipe check <stage>` → repeat.
Stop and ask at every `needs human` stage. Never run `approve`, `skip`, `freeze`, `decide` or `select` on your own:
those commands record a human's name. Never edit files under `state/`. `mlpipe check <stage> --json` gives the
verdict as JSON (`ok`, `reasons`, `evidence`) for the next step to read.

## Layout

```
project.yaml  PROJECT.md  queue.tsv      spec, policy page, job queue (human-edited)
DECISIONS.md  JOURNAL.md                 written by mlpipe
data/splits.csv                          one row per item
runs/<name>/                             args.json, preds_val.csv, preds_test.csv, model files
runs/leaderboard.csv  runs/queue.log
reports/results/final_table.csv          the only source of numbers for documents
reports/data_inventory.md
state/                                   stage verdicts, freeze snapshot, decisions, test-access log
mlpipe/  tests/                          the tool (python -m pytest tests)
```
