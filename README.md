# Business Entity Resolution

**Amazon ML Challenge 2026 · Team ZeroCivicSense**<br>
Manthan Somani (team lead) and Charchit Sharma

Which listings belong to the same business when IDs differ, names are misspelled
and addresses may be missing? We built a CPU pipeline that finds zero, one or
many matching listings from Sources 2 and 3 (S2/S3) for each canonical business
in Source 1 (S1).

Our submitted **V6 model scored 0.918 on the leaderboard**. We searched 9,969,589
listings for 1,732,544 businesses, scored 72,501,565 candidate pairs and returned
5,315,498 links. The [frozen LightGBM model](runs/model_v6_l63/) is included.

[Methodology](METHODOLOGY.md) · [Experiments](EXPERIMENTS.md) · [SageMaker inference](SAGEMAKER.md) · [Submission audit](reports/audit.json)

## Why we used two stages

In a [sample of 100,000 known matches](reports/dataset_profile.json), only
21.87% had identical normalized names and 8.29% had identical normalized
addresses. Yet 99.99% shared at least one name or address token. That gave us
a way to narrow roughly 17.3 trillion possible test pairs to **about 42
candidates per business** before computing the expensive similarity features.

```mermaid
flowchart TD
    A["S1 businesses"] --> C["Index rare name and address tokens"]
    B["S2 and S3 listings"] --> D["Find same-country candidates"]
    C --> D
    D --> E["Combine name, address and joint rankings"]
    E --> F["Up to 60 candidates per business"]
    F --> G["42 features and LightGBM probabilities"]
    F --> H["candidate_pairs.tsv"]
    G --> I["Apply country thresholds and resolve shared targets"]
    I --> J["matching_results.tsv"]
    H --> K["Audit coverage, IDs and containment"]
    J --> K
```

1. **Prepare the records.** [DuckDB](src/er/prepare.py) converts TSVs to Parquet.
   We preserve Unicode letters, combining marks and digits, lowercase the text
   and replace punctuation with spaces.
2. **Find plausible pairs.** [V3 blocking](src/er/retrieval.py) searches within
   each country using up to four rare tokens each from the name and address.
   A second lookup removes common legal suffixes, sorts the remaining words
   and joins them. For example, `Acme Robotics Inc` and `Robotics Acme LLC`
   share the signature `acmerobotics`. We combine the top 20 candidates by
   name, top 20 by address and top 20 by joint similarity, removing duplicates.
3. **Score every candidate.** [42 features](src/er/features.py) capture fuzzy
   similarity, token overlap, address-number conflicts, missing fields,
   rare-token evidence and script differences. We trained [LightGBM](src/er/train.py)
   from scratch with 1,000 trees and up to 63 leaves per tree. IDs serve as
   join keys, split keys and tie-breakers. The classifier never receives them.
4. **Decide which links to keep.** An S1 business needs at least one candidate
   at or above its activation threshold. We then keep all its candidates at or
   above the link threshold. If multiple businesses claim one target, the
   highest probability wins across all batches. Ties go to the larger S1 ID.

| Country | Activation threshold | Link threshold |
| --- | ---: | ---: |
| India | 0.59 | 0.59 |
| US | 0.72 | 0.63 |
| France | 0.72 | 0.63 |

For example, US scores of 0.80, 0.66 and 0.58 keep the first two links before
conflict resolution. With only 0.66 and 0.58 the business stays unmatched.
France appeared only in test, so we reused the US thresholds without French
validation. Other countries fall back to 0.65 for both thresholds.

## Results and limitations

We optimized **macro F0.5**, averaging the score across S1 businesses. The metric
weights precision more heavily than recall. For a business with no true matches,
only an empty prediction earns credit.

| Measurement | Result | Evidence |
| --- | ---: | --- |
| Development macro F0.5, country rules | 0.925487 | [Tuning results](runs/model_v6_l63/decision_tuning.json) |
| Frozen holdout macro F0.5 | 0.923782 | [10,000 businesses](runs/model_v6_l63/holdout_frozen_evaluation.json) |
| Holdout pair precision / recall | 97.38% / 85.85% | [Link counts](runs/model_v6_l63/holdout_frozen_evaluation.json) |
| Recorded leaderboard score | **0.918** | [Submission record](reports/package_manifest.json) |

Of 4,883 missed holdout links, 2,648 never reached the classifier. Cross-script
names, heavy spelling changes and missing information remain difficult.
Historical evaluation resolved competing targets **before** activation on
sampled S1 groups. The submission activated businesses **before** resolving
competition across the full test set. Test labels were unavailable, so the
leaderboard score comes from the team's record.

## Install and run the tests

Use 64-bit Python 3.13. We tested with Python 3.13.12 on Windows. From the
repository root in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD/src"
python -m unittest discover -s tests -v
```

On Linux or macOS, run

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python -m unittest discover -s tests -v
```

The tests use synthetic records and run without challenge data or AWS.
[The end-to-end test](tests/test_reproduce.py) checks the model checksum,
predicts matches in three countries, audits both files and resumes the run.
The pipeline test also runs the organizer validator when available.
Linux may need the OpenMP runtime for LightGBM.

## Run inference with the submitted model

Use an authorized copy of the challenge data. A full run can take several
hours. Allow roughly 16 GB RAM and 40 GB free disk for preparation, intermediate
files and the audit. These are planning estimates. No GPU, external business
lookup, hosted model or retraining is required.

With the environment active, choose **one** input format.

```bash
python src/reproduce.py --archive "path/to/student_resource.zip"
```

Or point to the extracted `dataset/` directory containing
`test/test_source1.tsv`, `test/test_source2.tsv` and `test/test_source3.tsv`.

```bash
python src/reproduce.py --dataset "path/to/student_resource/dataset"
```

Each TSV has the columns `entity_id`, `business_name`, `business_address`
and `country`. The [entry point](src/reproduce.py) prepares the inputs, runs
the frozen model, assembles the outputs and audits them. It copies the files
from `output/model_v6_l63/` to `regenerated_output/` by default. Override the
copy destination with `--output`.

| Output file | Contents | Original run |
| --- | --- | ---: |
| `candidate_pairs.tsv` | All scored target IDs per S1 | 72,501,565 pairs |
| `matching_results.tsv` | Final matched target IDs per S1 | 5,315,498 links |
| `audit.json` | Coverage, ID, duplicate and containment checks | [Passed](reports/audit.json) |
| `provenance.json` | Configuration, thresholds, model digest and batch count | [87 batches](reports/provenance.json) |

Both TSVs contain one row per S1 with comma-separated target IDs in the second
column. The run left 124,594 businesses unmatched. The audit checks structure
and consistency. Only labeled data can measure matching quality.

### How we ran all 87 batches

We split S1 into 86 batches of 20,000 and one of 12,544. Each batch searched
the complete S2/S3 pool. We started locally and ran six SageMaker jobs covering
batches 51–87. Local work continued in parallel. The importer kept completed local
work, so the [final checkpoints](reports/inference_batches.csv) used local batches
1–59 and cloud batches 60–87.

[Final assembly](src/er/predict.py) required all 87 completion markers.
It combined 5,603,659 accepted pairs and removed 288,161 competing claims
to produce 5,315,498 unique target assignments. The
[cloud runbook](SAGEMAKER.md) includes the exact ranges and merge commands.

To run one batch first, then resume and audit locally, use these commands
in a fresh checkout with the environment above.

```bash
python src/reproduce.py --archive "path/to/student_resource.zip" --prepare-only
python -m er.predict --run model_v6_l63 --batch-size 20000 --max-batches 1
python -m er.predict --run model_v6_l63 --batch-size 20000
python -m er.audit --output output/model_v6_l63
```

The benchmark stops before final assembly on the full dataset. Rerun the same
inference command after interruption. Keep the same model, inputs, settings and
batch size. Use a fresh checkout for different data because prepared tables and
token frequencies are cached. Fresh preparation can change Parquet row order,
so compare candidate sets by S1 ID when file hashes differ.

## Retrain from scratch

The original V6 reused V5's sampled queries, candidates and features. The command
below regenerates those inputs, trains a separate `model_v6_retrained`, tunes
the country rules and runs inference. The archive must also include the three
training tables and `dataset/train/train_ground_truth.tsv`.

```bash
python src/reproduce.py --archive "path/to/student_resource.zip" --retrain
```

We ranked S1 IDs deterministically with seed `20260928` and reserved 100,000
businesses for fitting, 10,000 for development and 10,000 for holdout.
Each business and its labels stay together. Token frequencies use unlabeled
S1 text from the relevant split, including held-out records. We never add
missed true matches to candidate lists. See [the experiment log](EXPERIMENTS.md)
for training-only commands, split differences and the V1–V6 comparison.

## Repository guide

- [Source](src/er/) and [tests](tests/) cover preparation through evaluation and export.
- [Run artifacts](runs/) contain six trained models, configurations, threshold sweeps and aggregate reports.
- [Reports](reports/) include the data profile, model structure, batch statistics, output checksums and original package manifest. The manifest describes the private submission ZIP.
- [Scripts](scripts/) include profiling, SageMaker launchers, shard integration and historical packaging utilities.
- [V7 research notes](V7_HANDOFF.md) describe proposed experiments. V6 was the submitted system.
- [Dependency notices](licenses/) and [environment metadata](reports/environment.json) document the tested environment. [Earlier cloud pins](requirements-cloud.txt) are preserved separately.

The public repository excludes organizer data and utilities, row-level labels
and predictions, private submission archives, caches and virtual environments.
The archive preparation command extracts the organizer validator locally.
