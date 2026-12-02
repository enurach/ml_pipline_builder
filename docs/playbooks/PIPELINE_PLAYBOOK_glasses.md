# Model project playbook: from problem to shipped model

Draft, 2026-12-02. Reconstructed from the glasses gate project (`~/Nn/glasses_research`, Nov–Dec 2026).
Each stage says **what we did here**, **what it produced**, **the gate to pass before moving on**, **what went
wrong** and **how it could be automated**. The goal is to turn this into a reusable checklist, and later into an
agent workflow.

Legend: 🧑 = needs a human decision · 🤖 = an agent can do it · ⚠️ = a mistake we actually made

---

## Timeline of this project

| Date (2026) | Milestone |
|---|---|
| Nov 20–23 | Data inventory, leakage audit, pseudo-labels, verified sets, CPU experiments → **MVP** (EdgeNeXt-XXS, 128 px, ~2 ms). Report 23 Nov |
| Nov 24 | D15 (current production) declared **test only** 🧑 |
| Nov 26 | Gate policy fixed: forehead glasses count; CPU budget no slower than old YOLO 🧑 |
| Nov 26–29 | GPU training v2: re-crop at 320 px, per-dataset caps, 58-run holiday queue, then teacher/KD/EMA queue, all single seed |
| Nov 29 | Best run `n_xs_e20_lr5e4` (EdgeNeXt-XS, 224 px, 20 ep) |
| Nov 30 | Review of the best model's mistakes (228 relabels), final table, PDF report, clean-up |
| Dec 1 | ONNX export + equivalence check, CPU speed, preprocessing check, deployment zip, end-to-end package check |
| Dec 2 | Service integration tests, threshold analysis, input-sensitivity test, results deck |

Result: on hard production faces, missed glasses went from 63 % (old YOLO) and 35 % (MVP) to 2.6 %, with
FRR 0.5 %, at 11 ms on one CPU thread (old YOLO: 488 ms).

---

## Stage 0. Frame the problem 🧑

**Do here**
- One sentence: what decision the model makes, and on what input. Here: "after the production face detector, decide
  whether the face wears glasses; reject the photo if so".
- Label policy and edge cases, written down: forehead glasses, sunglasses, glasses being adjusted, masks or prints
  showing glasses. Here all of these count as glasses.
- Metric names and direction. Here FAR = glasses missed, FRR = no-glasses wrongly rejected. Write the definition
  in every report, because teams use FAR/FRR in opposite ways.
- Hard constraints: hardware (production CPU), latency budget (no slower than the old model), model size, threads.
- Baseline: what runs today and its numbers (old YOLOv10-m full image: 488 ms; D15 5.4 % / 7.8 %).
- Who decides the threshold or FRR budget, and when. (Here it was still open at the end. Decide it earlier.)

**Outputs:** a `PROJECT.md` with task, policy, metrics, constraints, baseline, owners.

**Gate:** the policy has example images for each edge case, and the owner signed off.

**Automate:** 🤖 drafts the questions and the policy page from a template; 🧑 answers them.

---

## Stage 1. Inventory the data

**Do here**
- List every source with: path, size, label type (human / pseudo / none), split info, subject/session IDs, domain
  (production, public, synthetic), date range, and any selection bias (here production was a liveness-score slice,
  so not representative of all traffic).
- Identify the **production-like** sources and mark one as the main target. Here: D15 (current production) and
  D7 (old production).
- Check the input matches production: same face detector and same boxes. Here the CSV boxes were compared with the
  production detector (median IoU 0.99–1.0 on 12 of 15 datasets; a few were lower).

**Outputs:** `data/README.md` (one line per file), `reports/data_analysis.md` (counts per source × split × label,
face sizes, attack types).

**Gate:** you know for every source what it is, how it was labelled and whether it can be used in train, val or test.

**Automate:** 🤖 scans folders and CSVs, writes the inventory table and stats, and flags missing IDs and odd sizes.

---

## Stage 2. Splits and leakage audit

**Do here**
- Split by **subject / session / source group**, never by image.
- Look for hidden duplicates: augmented copies (here Roboflow `.rf.` names), renders of the same few people
  (here 29k renders of 13 people in train, val *and* test), perceptual-hash duplicates.
- Re-group and re-split (here 80/10/10 by group).
- Decide test sets **now** and freeze them 🧑:
  - main production test (D15: human labels, never trained on);
  - hard production test (PROD_hard: cases where previous models disagreed or were unsure);
  - unseen-people test (OLD_unseen);
  - public/stress tests (v15, old).
- One **validation set for model selection** that is separate from all test sets (here `val_hard`, 972 reviewed
  production faces).

**Outputs:** `data/splits_v2.csv` with split, test_set, label, label_src columns; written by one script.

**Gate:** no subject or group appears in two splits (automated check); test sets are frozen and versioned.

⚠️ The original glasses dataset's own split leaked heavily. Its numbers looked great until it was re-split.

**Automate:** 🤖 runs the leakage checks (ID overlap, phash duplicates, file-name patterns) and fails the pipeline
if they find anything.

---

## Stage 3. Labels

**Do here**
- **Pseudo-labels** where there are no human labels: run the best existing models ("teachers") and keep only
  confident agreements. Here YOLO on the full image + YOLO on the face crop, with a rule (glasses if crop ≥ 0.8 and
  full ≥ 0.5, or crop ≥ 0.97; no glasses if crop < 0.1 and full < 0.25; else excluded, 9 %).
- **Measure the pseudo-label accuracy** on a human-labelled sample (here 98.8 % on random faces, 98.2 % on hard ones).
- **Human-labelled evaluation sets** (here `verified`: 637 random faces; `verified_hard`: 382 masks, prints and
  uncertain faces).
- A **labelling app** (`app/relabel_app.py`) with modes for each review list. Labels go to CSV files, never edited
  by hand.
- Production: model-consensus labels (MVP + YOLO crop) for the 1.1M faces; humans reviewed ~3.4k disagreements.

**Outputs:** label CSVs with a `label_src` column (human / pseudo / consensus / AI), the label app.

**Gate:** each test set's labels are human-made, blind to the model, and on every item; the label source of every
row is known.

⚠️ Labels picked by model disagreement are a biased sample (partial verification). Keep them in train and val,
not in the headline test.
⚠️ AI-made labels (Claude) were mixed into "verified" sets early on. Keep AI labels marked and out of test sets.

**Automate:** 🤖 teacher scoring, the label rule, building review queues, a first-pass AI label with its source
marked; 🧑 final labels on test sets.

---

## Stage 4. Input pipeline (crops) and cache

**Do here**
- Fix the exact preprocessing chain **once** and write it down: detector box → square of max(w,h)·1.3 around
  the centre → zero fill → resize. Here the training cache stores 320 px JPEG q95 crops; the loader resizes to 224.
- Cache crops to disk (`cache/crops320/`) so training doesn't decode full photos.
- Record cache name, scale and size in every checkpoint's args.

**Outputs:** `scripts/recrop.py`, `cache/crops320/`, `data/recrop_list.csv` (+ failures list).

**Gate:** a few crops checked by eye; a test that the inference code on the *original photo* gives the same output
as training on the cached crop (here: 3 flips out of 31k, caused by the JPEG step).

⚠️ `gr.data` defaulted to the **old** 1.6×/256 cache. An eval script that forgot `set_cache("crops320")` reported
FAR 1.3 % instead of 2.6 %. The wrong number went into the README and PDF and had to be reverted. Every eval
must read the cache from the checkpoint args.

**Automate:** 🤖 recrop jobs, a crop-grid preview, the "photo path = cached path" equivalence test.

---

## Stage 5. Quick baseline (MVP)

**Do here**
- Small budget, same for every run (here 60k faces, 4 epochs, CPU, 128 px).
- Compare backbones with **latency measured the production way** (ONNX Runtime, 1 thread, batch 1).
- Ship an MVP early if it beats the baseline. Here EdgeNeXt-XXS 128 px at 2 ms: AUC 0.998 on verified_hard,
  and far fewer false positives than YOLO on masks and small faces.

**Outputs:** an MVP report (`archive/reports/REPORT_MVP_2026-11-23.md`), MVP model.

**Gate:** the MVP beats the baseline on the frozen tests at the required speed.

**Automate:** 🤖 the backbone sweep + latency table.

---

## Stage 6. Main training and experiments

**Do here**
- One training script with every setting as a flag (`scripts/train_v2.py`). Each run writes `runs/<name>/`:
  `last.pt`, `log.txt`, `preds_val.csv`, `preds_test.csv`, `test_report.csv`.
- **Sampling caps per dataset and per subject** each epoch (`configs/caps_*.json`) so that big sources don't drown
  production data.
- Augmentations designed for the domain (`gr/aug_v6.py`: JPEG, occluders, overlays, rot90).
- **Experiment queue** (`scripts/queue_single.sh` + `configs/*_queue.tsv`): one job at a time, waits for free GPU
  memory, retries on OOM, caps GPU memory (`--mem-frac`) so it never hurts other people's training.
- **Single seed** per setting, given the time we had: treat differences of 1–2 faces as noise and say so in the tables.
- An automatic summary per queue (`runs/holiday_summary.md`, `runs/next_summary.md`).
- Change one thing at a time against the current best.

**What worked here:** 128 → 224 px input (large gain), XXS → XS (large gain), 20 epochs at lr 5e-4.
**What did not:** synthetic glasses (5–16 %), distillation, EMA, soft labels, three label-cleaning rounds, other
backbones.

**Outputs:** runs, queue summaries, a "what was tried" table in the README.

**Gate:** best run chosen **on validation only**; the test set is looked at once, for the final table.

⚠️ Running a GPU job next to another team's training: always cap memory, one job at a time, kill by PID only.

**Automate:** 🤖 queue generation from a search space, monitoring, summary tables, flagging within-noise
differences; 🧑 approves the search space and GPU budget.

---

## Stage 7. Error analysis and label review loop

**Do here**
- Score train/val/test with the best model (`scripts/score_train.py`) → list confident mistakes.
- Review them in the label app (here: v3 review 1,026 faces, best-model review 228 faces).
- Apply review files in the split builder so a rebuild never loses them.
- Retrain only if the relabels are large; re-score the tests with new labels either way.

**Gate:** review files are inputs of the split builder; the rebuild diff (labels changed, split changes) is printed
and checked.

⚠️ `build_splits_v2.py --help` was used as a "smoke test". The script has no argparse, so it ran and rebuilt the
splits, wiping 99 review labels. The final table was then computed on the wrong labels. Rule: every script gets
argparse (or a `--dry-run`), and nothing is smoke-tested with `--help` unless it parses arguments.

**Automate:** 🤖 builds the mistake lists, makes review grids, proposes labels (marked as AI); 🧑 confirms the labels
that go into tests.

---

## Stage 8. Final evaluation

**Do here**
- One script (`scripts/final_table.py`) computes every model × every test set: n, FAR, FRR, misses, false rejects,
  FAR at FRR 1 %, AUC; old baseline and MVP in the same table.
- **Operating points**: FAR at several FRR budgets, threshold calibrated on one half and measured on the other,
  95 % confidence intervals (`scripts/deck_numbers.py`).
- Per-source table at fixed thresholds, with FRR beside FAR.

**Outputs:** `reports/results/final_table.csv`, `deck_numbers.json`.

**Gate:** numbers cross-checked against each run's own `preds_test.csv` before they go into any document.

**Automate:** 🤖 fully.

---

## Stage 9. Export and equivalence

**Do here**
- Export to the serving format (ONNX, opset 17, dynamic batch, sigmoid inside) — `scripts/export_onnx.py`.
- Compare ONNX with PyTorch on **every** val + test face (`scripts/verify_onnx.py`): max probability difference,
  max logit difference, decision flips. Here: 5e-6, 0 flips on 38,380 faces. Bit-identical output is impossible
  across runtimes. Agree on a tolerance (1e-4) and "0 flips".
- Speed the production way: pinned to one core, one thread, one process, batch 1, median and p95
  (`scripts/speed_onnx_torch.py`). Here ONNX 11.1 ms, PyTorch 12.2 ms.

**Gate:** 0 flips, max diff within tolerance, latency within budget.

**Automate:** 🤖 fully.

---

## Stage 10. Deployment package

**Do here** (`deploy/glasses_onnx/` → `glasses_onnx_<date>.zip`)
- Model file + **minimal** inference code (here about 60 lines: crop, resize, normalise, run).
- An **input contract** in the README: image format (BGR uint8, full photo), box source, crop steps, threshold.
- `selftest.py` + an image + expected outputs (tolerance 1e-4), including edge cases (box partly outside the image).
- `bench.py`: latency per step on one thread, plus a CSV mode (`prod_speed_sample.csv`: 1,000 balanced production
  photos with expected outputs) that also checks accuracy and output equality.
- `requirements.txt` with tested versions.
- **Verify the zip itself**: unzip into an empty folder, import only from there, run on all original test photos
  (`scripts/verify_package.py`). Here: max diff 3e-8 against the reference, 0 flips on 31,193 faces.
- Decide preprocessing alternatives with data, not taste. Here photo → 224 directly was 0.7 ms faster but missed
  2 more hard glasses faces, so the training-style 320 → 224 chain was kept 🧑.

**Gate:** selftest passes from a clean unzip; package = reference on all test photos.

**Automate:** 🤖 fully (build, verify, version the zip).

---

## Stage 11. Service integration

**Do here**
- Test photos on a shared drive with expected outputs (`glasses_test_to_remove/expected.csv`): one clear positive,
  one clear negative, one borderline.
- Measure on the **deployed** service, not offline: sequential latency, load at 1–16 concurrent clients, a burst,
  and score equality against `expected_prob` (`scripts/load_test_service.py`, URL from `GLASSES_URL`).
- **Input-sensitivity test** (`scripts/preprocess_sensitivity.py`). Here:
  - JPEG re-encode and downscaling are harmless;
  - a 5–10 % different face box flips 9–15 of 2,826 decisions (hard-case FAR 2.6 → 3.9–6.5 %);
  - RGB instead of BGR is a serious bug (FAR 16 %).
  This tells the service team what must match exactly.

**Gate:** the service returns the expected outputs on the sample (within tolerance, 0 flips); load numbers are
measured.

⚠️ The service pod was in CrashLoopBackOff, so no load numbers yet. Ask for logs early. Typical causes: missing
package, model file not copied, non-headless OpenCV, numpy 2 mismatch.
⚠️ End-to-end client latency (140 ms) was mostly outside the model (18 ms): upload, detector, infrastructure.
Measure each step separately before reporting a total.

**Automate:** 🤖 the curl/load/burst runs and comparisons once a URL is given; 🧑 service access and deployment.

---

## Stage 12. Threshold decision 🧑

**Do here**
- Show FAR/FRR per production set across thresholds (0.9 … 0.05) and the operating-point table.
- Choose on validation; confirm on test; write down why (here 0.5 kept for now, 0.3 the alternative if misses cost
  more than ~4–5 false rejects, or if the service's face box differs).
- Put the threshold in one place (package constant) and re-run the package checks after any change.

**Gate:** the owner picks a threshold with a stated FRR budget.

**Automate:** 🤖 the tables and the trade-off summary; 🧑 the choice.

---

## Stage 13. Reporting

**Do here**
- Technical report for the team (PDF, 3 pages: `reports/glasses_model_report.pdf`).
- Results deck for management and other teams, **with no model names, architectures or training tricks**, plus a
  private presenter Q&A that maps the generic terms to the real ones (`presenter_qa_PRIVATE.md`, gitignored).
- Every number traced to a result file; a list of "number → file".

**Gate:** no number in a document that isn't in a result file; protocol (what FRR/FAR are measured on, how thresholds
are set, noise) stated on the slide.

**Automate:** 🤖 drafts from result files; 🧑 reviews wording and what is shown.

---

## Stage 14. Housekeeping

- `README.md`: current model, how to reproduce, layout, what was tried.
- `models/models.json`: preprocessing, threshold, metrics, speed, package name.
- `data/README.md`: one line per file. Old files to `archive/` with a note why.
- Delete caches and arrays nobody reads; keep raw labels and review files forever.

**Automate:** 🤖 fully, with a 🧑 OK before deleting anything.

---

## Cross-cutting rules (learned the hard way)

1. **Every number in a document must come from a file**, produced by a script, cross-checked against a second
   source (e.g. the run's own `preds_test.csv`).
2. **Never tune on test.** Selection on validation; thresholds on validation or on a calibration half.
3. **Report noise.** Single-seed differences of 1–2 faces are noise; give 95 % intervals for small counts.
4. **Every script has argparse** and a `--dry-run` if it writes shared files. No `--help` smoke tests otherwise.
5. **Eval settings come from the checkpoint** (cache, scale, size), never from library defaults.
6. **Equivalence tests at every hand-off:** training ↔ ONNX ↔ package ↔ service, each with tolerance and flip count.
7. **Production-way speed:** one pinned core, one thread, batch 1, median and p95, decode stated as in or out.
8. **Shared GPU etiquette:** memory cap, one job at a time, kill by PID only.
9. **Labels have a source column**; AI and disagreement-selected labels never go into headline tests.
10. **Decisions are written down with the date** (policy, test-only sets, threshold), so they don't get re-argued.

---

## Toward automation: suggested agent workflow

| Agent / step | Input | Output | Human gate |
|---|---|---|---|
| Intake | task description | `PROJECT.md` draft + open questions | 🧑 answers policy and budget |
| Data inventory | data paths | `data/README.md`, `data_analysis.md` | 🧑 confirms target domain |
| Split + leakage | inventory | `splits.csv`, leakage report (must be empty) | 🧑 freezes test sets |
| Pseudo-label | teachers + rules | labels with `label_src`, accuracy on human sample | 🧑 accepts accuracy |
| Review queue | model scores | review lists + AI suggestions | 🧑 labels test items |
| Baseline sweep | config grid | latency × accuracy table | — |
| Experiment queue | search space | runs + summary, noise flags | 🧑 approves GPU budget |
| Final eval | best run | final table, operating points, CIs | — |
| Export + verify | best run | ONNX, equivalence report, speed | — (fails on flips) |
| Package | ONNX + preprocessing | zip, selftest, bench, sample CSV, verified on all tests | — |
| Service test | `GLASSES_URL` | latency, load, burst, score equality, sensitivity | 🧑 deploys |
| Threshold | preds | trade-off tables | 🧑 chooses |
| Report | result files | PDF, deck, number→file list | 🧑 reviews |

Each agent writes its outputs to fixed paths and a JSON status (`ok` / `fail` + reasons), so the next step can
check its input before running. The "gates" column is where the workflow stops and asks.

---

## Open items in this project

- Threshold 0.5 vs 0.3: owner decision pending.
- Service: crash fixed? Then run `load_test_service.py`, check the 3 test photos, confirm the service's face box
  matches the production detector.
- Results deck: load and burst slides wait for the service measurement.
- Benchmark size: research notes say ~3,000+ independent glasses subjects are needed to claim FAR ≤ 0.1 %; the
  production test has 850 glasses faces.
