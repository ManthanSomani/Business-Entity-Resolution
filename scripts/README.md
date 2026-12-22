# Script guide

For a new checkout, start with [the main README](../README.md). The full
training and inference workflow needs only the source, model and authorized
challenge input. The packaging tools below were used for specific handoffs.

| Script | Purpose |
| --- | --- |
| [profile_challenge_data.py](profile_challenge_data.py) | Read the original ZIP and write aggregate source statistics and positive-pair similarities. |
| [package_sagemaker.ps1](package_sagemaker.ps1) | Bundle the prepared test tables, token frequencies, frozen model and worker code. Keep the resulting archive private. |
| [run_sagemaker_shard.sh](run_sagemaker_shard.sh) | Score a range of 20,000-row batches on a CPU worker and return a compressed archive. |
| [integrate_cloud_shards.ps1](integrate_cloud_shards.ps1) | Merge trusted worker results, preserve completed local batches, check coverage and optionally assemble and validate. |
| [run_sagemaker.sh](run_sagemaker.sh) and [launch_cloud_inference.py](launch_cloud_inference.py) | Run multiple processes on a single large instance. See [the runbook](../SAGEMAKER.md). |
| [verify_package.py](verify_package.py) | Verify the original private submission after extraction with `python scripts/verify_package.py --root path/to/extracted_submission`. |
| [validate_final_package.py](validate_final_package.py) | Historical packaging check. Requires the private staging tree, both original output copies, prepared data and first saved batch. Writes a validation record for the original submission. |
| [build_final_zip.py](build_final_zip.py) | Historical ZIP builder. Expects the reviewed `final_submission/` tree with its original metadata, outputs and dependencies. Regenerates the archive and SHA-256 file. |
| [package_v7_research_handoff.ps1](package_v7_research_handoff.ps1) | Rebuild the private research handoff from a populated workspace. It replaces its staging directory and ZIP and can include label maps and row-level results. |

The [original manifest](../reports/package_manifest.json) documents paths and
checksums inside the competition ZIP. The public tree keeps one copy of the
pipeline, omitting private staging directories and row-level artifacts.
