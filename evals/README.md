# Reproduce the retrieval checks

For the [README results](../README.md#reproduce-the-results), run `uv run python evals/displayed.py` after local ingestion or `uv run python evals/hosted_evidence.py` after staging. Both run from the repository root without an API key.

For the 30-question evaluation, see the [operator guide](../docs/GUIDE.md#evaluation). The following checks exercise the [staged hosted reader](../deploy/vercel/README.md) from the repository root. They require no provider key.

## Library checks

```sh
uv run --no-sync python evals/language_audit.py
uv run --no-sync python evals/research_probe.py after
uv run --no-sync python evals/depth_probe.py freeze
uv run --no-sync python evals/depth_probe.py current
```

The depth probe generates questions from the corpus and excludes examples from the preceding research run. These are regression checks on known papers.

## External evidence

Create `data/independent` and save the original downloads there without unpacking them.

| File | Source |
| --- | --- |
| train.tgz | [QASPER train and development](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz) |
| test.tgz | [QASPER test](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz) |
| hot.parquet | [HotpotQA distractor validation](https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet) |

Use Node 24 and the locked Python environment. In PowerShell, set `$env:RUN_FILE='current.jsonl'` and `$env:REPORT_DIR='current'`. In Bash, use `export RUN_FILE=current.jsonl REPORT_DIR=current`.

```sh
uv run --locked --with "pyarrow==27.*" python evals/external_cases.py
uv run --no-sync python evals/external_run.py --contextual
uv run --no-sync python evals/external_score.py
node evals/context_display.mjs current current
```

The scorer checks the frozen input hash. The runner resumes completed groups and checks the model and input manifest. Use new file and directory names when changing the reader. To compare runs, replace the second `current` in the last command with the previous run name.

The 10,000 questions comprise 3,519 QASPER questions with their papers and 6,481 HotpotQA questions with candidate articles. Retrieval scoring checks complete annotated evidence sets. Display scoring separately checks the selected excerpts. It requires full supporting sentences on HotpotQA and accepts a 25-character excerpt from the annotated paragraph on QASPER. This proxy does not establish answer accuracy. Both datasets have been used during development.
