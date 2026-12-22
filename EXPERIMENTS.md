# Experiment log · 27 September 2026

## Data and compliance

All six source tables were extracted from the supplied resource ZIP and converted
to normalized Parquet. Train has 2,206,821 canonical S1 entities and 10,320,219
noisy S2/S3 records. Test has 1,732,544 S1 entities and 9,969,589 noisy records.
The original ZIP is unchanged. No business records were sent to an external identity lookup
service; no external entity database, pretrained checkpoint or lookup was used.
The model is trained locally from challenge data using MIT-licensed LightGBM.

France appears in test but not in labeled training data. US/India validation
cannot measure performance on French businesses. This distribution shift remains
an important unresolved risk.

## Evaluation protocol

V1 through V4 use the same deterministic 6,000 fit / 1,500 development / 1,500 holdout
S1 groups with seed 20260927. V5 and V6 use a separate 100,000 / 10,000 / 10,000 split with seed 20260928. Compare results within each split. Candidate retrieval searches the entire 10.3M-record noisy training
pool, not merely the targets of the sampled groups. Positives missing from
retrieval are not injected into its output. Empty truth and empty prediction earn
1, while a false match for a singleton earns 0. The score is averaged per S1.

Threshold selection uses development macro F0.5. V1 opened the initial holdout;
v2 through v4 did not re-open it. Further iterations should use development data and obtain
a fresh independently reserved final holdout if the original becomes overused.

## Results

| Experiment | Development macro F0.5 | Development candidate oracle | Holdout macro F0.5 | Retrieval time for 9,000 S1 |
|---|---:|---:|---:|---:|
| v1: single lexical ranking | 0.89630 | 0.93896 | 0.89321 | 187 s |
| v2: complementary name/address views | 0.89401 | 0.94591 | Not evaluated | 43 s |
| v3: v2 plus whole-name rescue | 0.90844 | 0.96185 | Not evaluated | 51 s |
| v4: v3 plus character MinHash | 0.91345 | 0.96686 | Not evaluated | 542 s |
| v5: v3, 100k fit groups | 0.91973 | 0.96926 | Not evaluated | Sharded |
| v6: v5 data, 63 leaves/1,000 trees | 0.92407 | 0.96926 | 0.92378 | Reused v5 candidates |

The candidate oracle assumes a perfect classifier: retain every retrieved true
match, reject every false candidate. It is an upper bound for **this candidate
set on these validation entities**, not a promised test score.

V2 is faster and has higher blocking recall (89.74% versus 87.03%), but has NOT
improved the aggregate development matching score. Its India development score
improved from 0.82587 to 0.84306 while US decreased from 0.94108 to 0.92640.
V3 adds whole-name signatures independent of the token-frequency cutoff and
prefilter ties. It raises development blocking recall to 91.88%, India macro
F0.5 to 0.86188 and US macro F0.5 to 0.93805. Its selected probability threshold
is 0.65; target assignments remain independent because the sampled development
comparison did not favor enforcing uniqueness. V3 is the preferred initial
development baseline, not a proven holdout or leaderboard improvement.
None of these versions should be described as competitive with a 0.986 leaderboard.

Country-aware entity decisions raise v6 development macro F0.5 to 0.92549.
The frozen one-time 10,000-entity holdout score is 0.92378 (US 0.94313,
India 0.89356), pair precision 0.97380 and pair recall 0.85847. The holdout
candidate oracle is 0.96929. Do not optimize further against this opened holdout.
France has no labeled examples; its provisional rule reuses the US thresholds.

V4 improved retrieval but took 542 seconds for only 9,000 sampled queries, versus
51 seconds for v3. The full production run therefore uses v3 blocking with the
larger v6 classifier. Exact high-confidence anchor expansion was also tested on
development: it raised v3 from 0.90844 to only 0.90916 and the candidate oracle
to 0.96436, so it was not added to production inference.

## Error evidence and next experiments

1. Missing addresses and reordered names were under-ranked by v1. Separate
   name-only retrieval and sorted-token comparisons in v2 address part of this.
2. Literal-token blocking misses cross-script Indian names, concatenations,
   abbreviations and heavy misspellings. Add character-level retrieval and/or
   aliases learned only from fit-group labels, never development/holdout labels.
3. The matcher also rejects true candidates. Increase fit groups and inspect
   development false negatives/positives before adding a costly neural model.
4. For a new larger-fit experiment, freeze existing dev/holdout IDs: do not just
   increase `--train-size` with the same seed, since that would absorb the old
   development and holdout groups into fitting.
5. Compare improvements on the same development groups and candidate pool, then
   run one fresh frozen holdout. Optimize macro F0.5, not accuracy or pair F1.

## Verification and artifacts

The v2 test throughput benchmark covered 20,000 S1 records (7,685 US, 9,263
India, 3,052 France), searching all test S2/S3. It produced 819,393 candidates
and 58,596 predicted links in 264.2 seconds: retrieval 158.0 seconds, scoring
103.7 seconds, plus export. Linear extrapolation to 1,732,544 S1 records is
approximately 6.4 hours, excluding final full-file assembly and validation.
This is a rough estimate, not a completion-time guarantee; later batches and
resource contention can change throughput. The v3 runtime is not benchmarked on
test. Predicted link counts do not measure accuracy without test labels.

The initial six unit/integration tests passed, including metric edge cases, Unicode handling,
missing addresses, retrieval, TSV export, candidate containment, and both our
disk-backed audit and the organizer validator on a small synthetic fixture.
These fixture checks are not a claim that full test outputs have been validated.

Models, configurations, threshold sweeps and aggregate reports are in
`runs/baseline_v1` through `baseline_v4`, plus `model_v5_100k` and
`model_v6_l63`. The frozen full-test inference run is resumable from
`runs/model_v6_l63/test_batches/`.
A benchmark stopped by `--max-batches` deliberately does not produce
a submission-sized `matching_results.tsv`.

## First leaderboard submission

The complete `model_v6_l63` output was assembled from 87 validated 20,000-row
batches (the final batch is smaller), passed both the disk-backed project audit
and the organizer validator, and was submitted on 27 September 2026. The portal
reported an evaluated leaderboard score of **0.918**. This is 0.00578 below the
one-time frozen holdout macro F0.5 of 0.92378, so the local estimate was
directionally reliable. The score does not meet the V7 target; future work must
raise the candidate oracle and then reduce classifier/decision errors.

## Reproduce the training stages

Use the [activated environment](README.md#install-and-run-the-tests) from the
repository root. Use fresh run names to keep the published artifacts intact.
The optional profiling command produces the summary statistics used in the README.

```bash
python scripts/profile_challenge_data.py "path/to/student_resource.zip" profile.json
python -m er.prepare --archive "path/to/student_resource.zip" --split all
python -m er.train --run example_v3 --strategy v3
python -m er.train --run model_v6_retrained --strategy v3 --train-size 100000 --dev-size 10000 --holdout-size 10000 --seed 20260928 --tokens 4 --max-df 3000 --top-k 60 --estimators 1000 --leaves 63
python -m er.decision_tune --run model_v6_retrained
```

The V3 command is optional. It uses the smaller split. The V6 command rebuilds
the V5 candidate pool directly. The original `--reuse-data-from model_v5_100k`
optimization requires locally generated Parquet and truth files, which stay out
of Git. Training writes its base decision and feature gains to `report.json`.
Country tuning writes `decision_tuning.json` separately. Use the latter for
the tuned development score.

For a one-time evaluation of a frozen retrained model, run

```bash
python -m er.evaluate_saved --run model_v6_retrained --partition holdout
```

This evaluates the historical decision order described in [the methodology](METHODOLOGY.md).
The original V6 holdout has already been inspected. A new research claim needs
independent groups. The [V7 plan](V7_HANDOFF.md) lists ideas for future work.

## Submission verification

The [audit](reports/audit.json) covers both final files. The [packaging report](reports/package_validation.json)
records the earlier 32-query reproduction against all 9,969,589 targets and the
SHA-256 values of both TSVs. Reassembly from all 87 saved checkpoints reproduced
both digests. This check reuses the original scores. A fresh end-to-end run may
order the candidate rows differently after preparing the input tables.

## Methodological references

- [AutoBlock](https://arxiv.org/html/1912.03417v1) motivated combining complementary retrieval views. Our retriever uses lexical keys.
- [Splink term frequency](https://moj-analytical-services.github.io/splink/topic_guides/comparisons/term-frequency.html) explains why agreement on rare values is informative.
- [LightGBM](https://github.com/lightgbm-org/LightGBM) supplies the gradient-boosted tree classifier.
- [Dedupe](https://docs.dedupe.io/en/latest/API-documentation.html) provides background on linking records across sources.
