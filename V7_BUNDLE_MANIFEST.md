# V7 Research Handoff Bundle Manifest

This archive is a compact research and source-code handoff. It is not the final challenge submission and does not contain raw challenge data or completed test predictions.

## Included

- `V7_HANDOFF.md`: full architecture, limitations, metrics, gates, and research plan.
- `V7_RESEARCH_PROMPT.md`: strict prompt for another researcher/agent.
- Project documentation: `README.md`, `EXPERIMENTS.md`, `SAGEMAKER.md`.
- `requirements.txt` and `.gitignore`.
- All Python source under `src/er/`.
- All tests under `tests/`.
- All operational scripts under `scripts/`.
- Challenge-provided explanatory documentation and validator, but not challenge record tables.
- Every top-level text artifact from the historical run directories: JSON
  configurations/reports/threshold sweeps/truth maps, development/holdout TSVs,
  and frozen LightGBM `model.txt` files.

## Excluded intentionally

- `.venv/`: machine-specific environment.
- `data/dataset/**/*.tsv` and prepared Parquet tables: several gigabytes of licensed challenge data; the teammate should use their authorized copy.
- `cache/`: reproducible intermediate data and DuckDB scratch files.
- `tmp/`: extracted media and diagnostics unrelated to V7 source handoff.
- `output/`: final predictions are assembled separately.
- `runs/*/test_batches/`: hundreds of megabytes of live/full-test artifacts.
- Candidate/feature/scored/query Parquet files: large reproducible derived data.
- `sagemaker_v6_bundle.tar`: approximately 835 MB and already stored separately in S3.
- Cloud credentials, AWS configuration, account tokens, and secrets: never included.

## Why “every file” is not copied literally

Raw datasets, live inference batches, caches, and model/data artifacts would make the archive multiple gigabytes, risk redistributing challenge data unnecessarily, and could capture mutable inference state. The bundle instead contains every human-authored source/config/document needed to audit the approach and research V7, plus compact measured reports. `INVENTORY.txt` records the exact files included with sizes and SHA-256 hashes.

## Reproduction requirements

The teammate needs an authorized copy of the challenge resource data. Follow `README.md` to prepare it. Do not use external business data or identity lookups.
