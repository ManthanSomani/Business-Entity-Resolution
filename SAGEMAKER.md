# Running V6 on local and SageMaker CPUs

We trained the model locally. SageMaker workers ran the same frozen Python
inference code on disjoint ranges of S1. Every worker needed all of the S2 and
S3 listings. Splitting those targets would change the candidate rankings.

## What went into the submission

The six downloaded archives covered batches **51–57, 58–63, 64–69, 70–75,
76–81 and 82–87**. Local inference had also completed 51–59. The merge kept
those local results and skipped their cloud copies. The three files used in
assembly for every batch from 60 through 87 matched the staged cloud files.

| Checkpoints used | Businesses | Pairs scored | Accepted before global assignment |
| --- | ---: | ---: | ---: |
| Local 1–59 | 1,180,000 | 49,380,080 | 3,815,673 |
| Cloud 60–87 | 552,544 | 23,121,485 | 1,787,986 |
| Total | 1,732,544 | 72,501,565 | 5,603,659 |

[Per-batch counts and timings](reports/inference_batches.csv) come from
`complete.json` files. Workers overlapped in time, so adding their durations
does not give elapsed wall time.

## 1. Prepare one shared input bundle

Use the [PowerShell environment](README.md#install-and-run-the-tests) and an
authorized copy of the original ZIP. The first batch creates the token-frequency
cache that the packaging script needs. All workers must use the same prepared
Parquet files, model and decisions. Separate preparations can reorder the S1 rows.

```powershell
python src/reproduce.py --archive 'C:/path/to/student_resource.zip' --prepare-only
python -m er.predict --run model_v6_l63 --batch-size 20000 --max-batches 1
.\scripts\package_sagemaker.ps1
$Bucket = 'REPLACE_WITH_PRIVATE_BUCKET'
aws s3 cp .\sagemaker_v6_bundle.tar "s3://$Bucket/project/sagemaker_v6_bundle.tar"
```

The archive contains test data and must stay private. Use a private bucket and
a SageMaker role with access to the project and results prefixes. The local
machine needs the AWS CLI for the S3 examples. The archive omits local checkpoints
and training data. Scripts install the tested root requirements. The earlier
cloud dependency list is in [requirements-cloud.txt](requirements-cloud.txt).

To cover the local portion, continue from batch 2 through 59. The Python CLI
uses zero-based indices with an exclusive end. It skips completed batches.

```powershell
python -m er.predict --run model_v6_l63 --batch-size 20000 --end-batch 59 --no-assemble
```

## 2. Run the remote ranges

In a fresh SageMaker terminal on each worker, use a Python 3.13 environment and
unpack the same bundle. Set the bucket variable to enable automatic upload.

```bash
mkdir -p ~/amazon-ml
cd ~/amazon-ml
export BUCKET='REPLACE_WITH_PRIVATE_BUCKET'
aws s3 cp "s3://$BUCKET/project/sagemaker_v6_bundle.tar" .
tar -xf sagemaker_v6_bundle.tar
```

The [shard wrapper](scripts/run_sagemaker_shard.sh) accepts **one-based,
inclusive** batch numbers. Run one command per worker, or run them sequentially
in the same directory. For a new run with local batches 1–59 complete, you can
omit 51–57 and change 58–63 to 60–63 to avoid duplicate computation.

```bash
bash scripts/run_sagemaker_shard.sh 51 57
bash scripts/run_sagemaker_shard.sh 58 63
bash scripts/run_sagemaker_shard.sh 64 69
bash scripts/run_sagemaker_shard.sh 70 75
bash scripts/run_sagemaker_shard.sh 76 81
bash scripts/run_sagemaker_shard.sh 82 87
```

The wrapper sets a 2,200 MB DuckDB memory limit, one DuckDB thread and two
LightGBM threads. It writes only the three files needed per batch into a
compressed archive. Those are `accepted.parquet`, `candidate_pairs.tsv` and
`complete.json`. Rerunning a range reuses completed checkpoints. Verify the
uploads and stop the compute resources when finished.

## 3. Merge, resolve conflicts and validate locally

Use a clean download directory containing only your trusted archives from this
run. Check model, input and batch-size consistency before merging. The importer
checks file presence and coverage but cannot verify remote model provenance.
It recreates the scratch directory `cloud_shard_staging/` on each invocation.

```powershell
aws s3 cp "s3://$Bucket/results/" .\cloud_shards\ --recursive --exclude "*" --include "cloud_shard_batches_*.tar*"
.\scripts\integrate_cloud_shards.ps1 -ShardDirectory .\cloud_shards -AssembleAndValidate
```

The [importer](scripts/integrate_cloud_shards.ps1) preserves completed local
batches. It checks all 87 directories before invoking the following steps.
These commands can also be run individually once all files are present.

```powershell
python -m er.predict --run model_v6_l63 --batch-size 20000 --assemble-only
python -m er.audit --output output/model_v6_l63
python data/utils/validate_submission.py --matching output/model_v6_l63/matching_results.tsv --candidate output/model_v6_l63/candidate_pairs.tsv --test-dir data/dataset/test --check-ids
```

The organizer validator can consume substantial memory. The project audit uses
disk-backed joins. For the [submitted files](reports/package_validation.json),
both TSVs had 1,732,544 data rows and every match appeared in its candidate list.

## Alternative for one large instance

For a separate cloud-only run, use a fresh copy of the bundle and start
`bash scripts/run_sagemaker.sh` instead of the range commands. It runs the
tests, then [launches workers](scripts/launch_cloud_inference.py) according
to available RAM and assembles after all workers succeed.

| Detected RAM | Workers | Batch size | DuckDB memory per worker |
| --- | ---: | ---: | ---: |
| 55–109 GiB | 2 | 30,000 | 14 GB |
| 110–159 GiB | 4 | 40,000 | 22 GB |
| 160 GiB or more | 5 | 40,000 | 26 GB |

A 40,000-row run has 44 batches. Keep these checkpoints separate from the
87-batch run. Monitor progress and audit the finished outputs on the instance.

```bash
tail -f cloud_launcher.log
# After assembly, stop following the log with Ctrl+C.
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
python -m er.audit --output output/model_v6_l63
aws s3 cp output/model_v6_l63/ "s3://$BUCKET/results/" --recursive
```

Use the original local test TSVs for the organizer validator. The cloud
bundle contains prepared Parquet inputs only.
