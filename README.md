# ml_pipeline_builder

`mlpipe`: one gated pipeline for every model project (frame → data → train → export → service → report).
The tool lives here once; each model project only holds its own spec and data.

- `PIPELINE.md` — the process, stage by stage, and the training script contract.
- `mlpipe/` — the tool. `tests/` — `python -m pytest tests`.
- `docs/playbooks/` — the glasses and watermark playbooks the pipeline was built from.

## Use in a project

```bash
pip install -e ~/Nn/ml_pipeline_builder     # once per Python environment; edits here apply at once
cd ~/Nn/<project>
mlpipe init                                 # project.yaml, PROJECT.md, queue.tsv
mlpipe status -v
```

Install it in the project's training environment too, so `scripts/train.py` can use
`from mlpipe import select_best`.

## Improving the pipeline

A lesson from a project becomes a check in `mlpipe/checks.py`, a test in `tests/`, and a line in `PIPELINE.md`.
Projects never copy the tool, so every project gets the fix.
