# Playbook: from "we need a model" to a delivered, measured service

Written 2026-12-02 from the watermark_detection project (Oct 2026 – Dec 2026). Part A is what actually happened.
Part B is a checklist to reuse on the next project. Part C lists the mistakes we made as rules. Part D sketches how to
automate the checklist (agentic). Items marked **(unverified)** are my reading of the logs, not something I re-checked.

Sources: `README.md`, `autoresearch/JOURNAL.md` (270 lines, every result), `autoresearch/METRICS.md`, `docs/history/`,
`docs/reference/`, `data/README.md`.

---

## Part A. What happened, in order

| When | Phase | What we did | What it taught us |
|---|---|---|---|
| 2026-10-22 | **0. Benchmark of what exists** | Ran 7 pretrained watermark detectors (boomb0om convnext-tiny, SigLIP2, YOLO11 variants, EffNetV2) on 4 small sets; fixed old code (timm API, py2) until the harness reproduced a published number (93.44 %). | A harness is only trusted after it reproduces a published number. Public detectors failed on our domain (real app logos, selfie frames). |
| 2026-10-27/28 | **1. Fine-tune + restructure** | Fine-tuned a pretrained classifier on public data + synthetic watermarks; then rewrote the repo layout (`src/`, `scripts/`, `autoresearch/`, `data/` data-only). | Moved from notebooks/scratch to a layout where every job is a script + a queue line. |
| 2026-11-13 | **2. Autoresearch loop starts** | Job queue (`queue.tsv` → `driver.sh` as a systemd user unit, watchdog timer), one training per GPU slot, leaderboard, journal. First experiments: seed repeat, DINOv3, in22k, extra public data, layer-wise LR decay, hard-negative loss, drop-path. | Measured **seed noise first** (SAFE ~0.2, HARD@1 ~1.5, SYN ~0.25 pp): differences below it are not real. |
| 2026-11-14…20 | **3. Data becomes the lever** | Built label sets by hand (N / W / U per frame), found D6 = Bumble logo on almost every live frame, D15 has 0 real marks, D10/D11 real marks, mined hard negatives from production scans, added a quota sampler (`--quota pool:n`). | Most gains came from data pools and labels, not from architecture. |
| 2026-11-20 | **4. Reporting rules** | After the user rejected tables: `METRICS.md` — D15 first, one threshold rule per table, classical metrics, n in every table. | Agree the table format before producing tables. |
| 2026-11-19…26 | **5. Pools B2 → B8** | ext_B2 … ext_B8 splits (frame cut for D7, ensemble-checked recent prod, D10 low-score clean, Kaggle/Roboflow marks, mined hard negatives). Found and fixed a D15 train/test leak (fixed in B6/B7). | Name every data version; keep the CHANGES.md of each split. |
| 2026-11-26…29 | **6. Speed and the pair** | Latency budget (~25 ms ideal, 100 ms edge, pair classifier + detector). ConvNeXt femto/pico classifier + YOLO26n detector, z-score fusion (w 0.65), thresholds on D15 2-fold. Biggest lever: no synthetic "plates" in classifier training (`--hardneg-p 0`). | Report speed as single process, single thread, sequential, decode included. int8 did not pay on this CPU. |
| 2026-11-28…30 | **7. Delivery** | fp32 ONNX single-pass service (`wm_service*.zip`), parity test against torch (max diff ~3e-5, 0 flips), config with thresholds, final PDF report. | Delivery = model + config + parity test + latency measured on the real thing. |
| 2026-12-01 | **8. Real service + comparison** | Load test of the dev service (c = 1…16, bursts), then comparison with another team's service on 27,889 images each (synthetic, public, real, D15). Presentation for CEO/ML team without model names. | The dev service was correct but slower and less overload-tolerant. A second team's service was ~1.9× faster. An ArgoCD tag bug (all-digit commit id → float tag) was found from the logs. |
| 2026-12-01…02 | **9. Lighter backbones** | MobileNetV4-small (FAR@cal1 3.30 vs femto 1.13) and EfficientViT-B0 (4.58). i45 looked broken (AUC 0.498) — cause was the checkpoint-selection rule, not the model; fixed and rerun as i46. | A bad "best" criterion can silently pick a collapsed checkpoint. |
| 2026-12-02 | **10. More data, hard negatives** | Counted real availability of prod data (1,311,528 frames, 317,155 sessions; only 1,114,311 actually downloaded), built `ext_B10hn5` (≤5 frames per session/subject for hard-negative pools), queued E1. | "Available" must be counted from files that exist, not from lists. |

Current best pair (single pass, FAR at FRR 1 % / 0.3 %): femto 544 + YOLO26n@640: 0.78 / 1.71, ~101–112 ms service;
pico 544 + YOLO26n@640: 0.71 / 1.53, ~136 ms.

---

## Part B. Checklist for a new project

Tick the box only with evidence (a file, a number, a log line). "Evidence" is what you write next to the tick.

### B0. Definition (before any code)
- [ ] One-sentence task and the **decision it feeds** (here: reject a frame in a liveness pipeline).
- [ ] The two error types named with a direction (here FRR = clean flagged, FAR = marked missed) and **which one is the budget** (FRR).
- [ ] Operating points fixed in advance (FRR 1 % and 0.3 %); metric names in English everywhere.
- [ ] Latency/compute budget: ideal and hard edge, hardware, **how it is measured** (threads, process, sequential, decode included).
- [ ] Deadline and who decides when to stop. Open questions listed and asked once.
- [ ] Constraints the owner stated (no second seeds, no GPU jobs for filler, what must not leak in presentations). Save them as memory/notes.

### B1. Baselines and harness
- [ ] Run existing public models on a small set; **reproduce a published number** to trust the harness.
- [ ] Record why each public model fails on your domain (domain shift, label definition).
- [ ] Decide: fine-tune vs train; write down the reason.

### B2. Data inventory (count real files)
- [ ] List every source with: rows in the CSV, files that **actually exist**, unique subjects/sessions, frames per subject, split.
- [ ] Separate **clean**, **marked/positive**, **hard negative**, **unlabeled**. Do not assume "model says live" = "clean for this task".
- [ ] Check missing files (we had 175,562 frames requested but not in the bucket).
- [ ] Per-session/subject caps decided (we use ≤5; show the effect: D7 cut by half, prod by <1 %).
- [ ] Write the table: available / local copy / in pool / per-epoch quota / seen per run.

### B3. Splits and leak control
- [ ] Split by **subject/session**, never by frame.
- [ ] A **calibration/test set that is never in training** (D15: 16,135 frames), checked by session id AND detection id (0 overlap, written down).
- [ ] Every data version has a name and a `CHANGES.md` (ext_B8 = ext_B7 + 3,000 mined hard negatives, etc.).
- [ ] When labels are changed (frames removed), the downstream pools and counts are rebuilt, and the date is noted.
- [ ] Held-out checks for each new pool: overlap with val/test groups = 0.

### B4. Labels
- [ ] A tiny label schema (N clean / W marked / U unsure) and a tool to produce review sheets by score band.
- [ ] Unsure frames are removed, not guessed.
- [ ] Label the **score bands that matter** (frames flagged at 0.1 / 1 / 5 % FRR), not random frames.
- [ ] Record how many real positives exist in the test set (D15 had 0; so FRR only, FAR measured elsewhere).

### B5. Metrics and reporting rules (write before the first table)
- [ ] Main table = the production-like set first; one threshold rule per table; n in every table.
- [ ] Threshold calibration protocol written down (here: 2-fold by session halves, noise ~0.15 pp).
- [ ] Read columns **by header name**, never by position (we read the wrong column once: det19 7.7 vs 9.7).
- [ ] Synthetic and public sets are secondary and labeled as stress tests.
- [ ] Noise floor measured with a repeat seed **before** comparing methods; gaps under it are not claims.

### B6. Training setup
- [ ] One script, one config file per run, all arguments logged in the first log line.
- [ ] Single-change experiments (one flag vs the baseline run).
- [ ] EMA weights; checkpoint selection rule **must reject degenerate checkpoints**: only consider evals that satisfy the budget (FRR ≤ limit), fall back to last. (We lost i45 to this.)
- [ ] Sampler with per-pool quotas and a rotating cursor; record the quota and the actual draws.
- [ ] Memory guards (`MemoryMax`), never evaluate on the GPU while training.
- [ ] Resume works (`_last.pt`), tested once.

### B7. Experiment queue
- [ ] Queue file with `name <tab> data <tab> args`; a driver; state files (`started/done/failed`); a watchdog that alerts when the queue is nearly empty.
- [ ] Every job ends with: final eval, rank table, journal paragraph with the key columns by name.
- [ ] Keep the queue non-empty **only with justified jobs** (the user does not want filler).
- [ ] A fixed list of ideas with expected effect and cost, ordered; failed ideas stay listed with the reason.

### B8. Model selection
- [ ] Rank by the **main metric at the operating points** (FAR@D15cal1 and cal0.3), not by val AUC.
- [ ] Check the whole pair: classifier alone, detector alone, fused (weights swept; ours 0.65).
- [ ] TTA (flip) and ensembles are a final decision, not a selection tool.
- [ ] Lighter backbones are compared on the same recipe and the same columns, with the latency next to FAR.

### B9. Speed and delivery
- [ ] Export to ONNX (dynamic shapes); parity: max |diff| on ≥200 frames and flips = 0.
- [ ] Single-thread sequential latency, idle machine, decode included; p50 and p95.
- [ ] Package: model, config with thresholds/constants, parity test, README, versioned.
- [ ] Config thresholds come from the final pipeline (single pass, fp32), not from the research one (flip, fp16).

### B10. Real service test
- [ ] Same inputs through the deployed endpoint: scores equal the offline scores (tolerance 1e-5, 0 flips).
- [ ] Load: sequential, closed loop (1, 2, 4, 8, 16 clients), burst, Poisson at 50/80/100 % of capacity; record p50/p95/p99, errors, rps.
- [ ] Do not blame the wrong cause: separate client time, server time, queue wait.
- [ ] Compare against any other implementation of the same task on **the same protocol** (here 27,889 images each).

### B11. Reporting
- [ ] A results document (PDF/markdown) built from files by a script, so numbers can be regenerated.
- [ ] A presentation version: no model names, no technology, only protocol + numbers; a private Q&A file with the mapping.
- [ ] Every number in a deck traceable to a file.

### B12. Hand-off and maintenance
- [ ] README with layout, how to train/evaluate/fuse, honest limits.
- [ ] Journal is up to date; stale queues and docs cleaned (`CLEANUP_*.md`).
- [ ] Deployment notes for the ops side (image tag as string, health check, timeouts).

---

## Part C. Mistakes we made, as rules

| What went wrong | Rule |
|---|---|
| D15 test frames were in training (B2/A1d) → optimistic numbers | Check overlap by session and by detection id before every release. |
| Read the wrong column (det19 7.7 vs 9.7) | Parse tables by header name. |
| "Best" checkpoint chosen by min FAR@1 % with FRR 99.5 % (i45) | A selection criterion must include the constraint it optimizes under. |
| "Available" frames counted from lists, not from files (1.31 M listed, 1.11 M downloaded) | Count what exists on disk/share; report both. |
| Counted "all" for pools with caps and different sources | Always show a table: available / local / pool / quota / seen. |
| Said local training slows the dev service (wrong) | Separate network and server causes; verify before explaining. |
| Our dev service failed the first 288 requests of a run (not investigated) | Log and investigate transient failures; re-run but note them. |
| Queue idle ~13 h and ~15 h on two occasions (heartbeat expired after 7 days) | A watchdog must alert on idle GPU; schedulers expire, so re-arm. |
| Unrequested filler runs / second seeds | Respect "no filler, no second seeds"; every job has a written reason. |
| Image tag `7.683288e-09` (all-digit commit id read as float) | Quote tags as strings in deployment config. |
| Deck had technical subtitles and a "next steps" slide | Presentation = results and protocols only; ask once what must not be shown. |
| `pkill -f` matched my own shell | Never `pkill -f` with a pattern that appears in your own command line. |
| `cp` aliased to interactive hung a script | In scripts use `cp -f` or Python `shutil`. |

---

## Part D. How to automate it (agentic)

**Idea:** the checklist becomes a state machine. Each item has: a check that runs a command and returns evidence, a
status (todo / passed / failed / needs human), and an owner (agent / human). The agent never ticks without evidence.

### D1. Components
1. **Project spec file** (`project.yaml`): task, budgets, operating points, constraints, metric definitions, split rules.
2. **Checks library** (one script per B-item): `check_split_leak.py`, `check_file_counts.py`, `check_parity.py`, `check_checkpoint_rule.py`, `check_noise_floor.py`, …. Each prints a JSON verdict.
3. **Queue + driver + watchdog** (we have it): add "idle GPU > 30 min → page the agent".
4. **Journal writer**: after every job, a fixed paragraph template (job, change vs baseline, key columns by name, verdict, next).
5. **Planner**: reads the journal + ideas list, proposes ≤3 single-change jobs with expected effect and cost; a human approves the first batch of any new direction.
6. **Reporter**: rebuilds tables/PDF/deck from files; refuses numbers without a source file.
7. **Memory**: owner preferences (language, speed protocol, no filler, no second seeds, leak rules).

### D2. Guardrails for an agent
- Never start GPU eval while training; never delete data/checkpoints without listing them first.
- Facts first: before stating a cause, run the check that would falsify it (the dev-service slowdown claim was wrong).
- Any change to `train.py` goes with a syntax check and a one-line smoke test (a few steps).
- Do not queue paid/long jobs on a hypothesis that was not discussed (E1–E4 plan was approved before queueing).
- External sends and publishes need the owner's OK.

### D3. First things to automate (highest value, lowest effort)
1. Data inventory table (B2) — a script that counts existing files per pool and prints the table.
2. Leak check (B3) — session and detection-id overlap between train and test.
3. Checkpoint selection rule + a unit test that feeds it a collapsed eval.
4. Rank-and-journal after each job with named columns.
5. Latency/parity bench from one command.

### D4. What stays human
Defining the budget and operating points, deciding label policy (what counts as clean), approving new experiment families,
choosing what to show externally.

---

## Part E. Templates

**Job journal paragraph**
`## DATE — name (what is different from <baseline>)` / data version / args that differ / result at FRR 1 % and 0.3 %
(classifier alone, fused) / latency / verdict (adopt / reject / noise) / next.

**Operating-point statement**
"FAR at the threshold that gives FRR 1 % on N clean production frames, calibrated on one session half and measured on the
other; noise ≈ 0.15 pp; single seed."

**Data pool row**
`pool | source | rows in source | files existing | subjects/sessions | pool size | quota per epoch | seen per run`

---

## Part F. To improve this playbook next
- Add the exact commands for every check (currently implied by scripts in `scripts/analysis/`).
- Add a "budget" section for time/GPU per phase (a femto run ≈ 1.5–2 h train + ~30 min eval on this machine).
- Decide where the project spec lives and write a minimal schema.
- Replace **(unverified)** items by checks; none are marked above, but E1–E4 results will update Part A.
