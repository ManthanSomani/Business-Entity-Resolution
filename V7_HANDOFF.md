# V7 Entity Resolution Research Handoff

**Project:** Amazon ML Challenge 2026 — Business Entity Resolution<br>
**Prepared:** 27 September 2026<br>
**Current production fallback:** `model_v6_l63`<br>
**V7 objective:** a scientifically valid macro F0.5 of at least 0.99, with strict promotion gates described below.

This document is the technical source of truth for a teammate researching V7. It describes the supplied data, the current V6 implementation, measured limitations, mathematical ceilings, rejected ideas, and an ordered V7 experiment plan. It does not claim that 0.99 is already achievable.

## 1. Non-negotiable rules

1. Use only the challenge data. Do not query business registries, maps, geocoders, web search results, commercial entity-resolution services, or external identity databases.
2. A software algorithm or library may be used only if its license and the challenge rules permit it. It must not perform an external entity lookup.
3. Preserve Unicode. Never delete Devanagari or other non-Latin text during normalization.
4. Split by Source-1 entity group. Every S2/S3 positive associated with a Source-1 entity must remain in the same fit/dev/final partition as that Source-1 entity.
5. Do not inject ground-truth positives into dev/final candidate sets.
6. Optimize macro F0.5 per Source-1 entity—not pair accuracy, micro F1, AUC, or retrieval recall alone.
7. Every reported score must name its dataset, split, candidate generator, model, thresholds, and whether the split was previously inspected.
8. Keep V6 inference immutable. V7 gets separate run names, caches, candidate files, models, and outputs.

## 2. Problem and data

Source 1 is the deduplicated reference source. For every Source-1 record, predict zero, one, or many matching records from Source 2 and Source 3. The leaderboard score is entity-level macro F0.5:

```text
F0.5 = 1.25 * precision * recall / (0.25 * precision + recall)
```

The metric weights precision more heavily than recall. A true singleton scores 1 only when its predicted set is empty and 0 when any false match is emitted.

Prepared record counts:

| Split/source | India | US | France | Total |
|---|---:|---:|---:|---:|
| Train S1 | 883,188 | 1,323,633 | 0 | 2,206,821 |
| Train S2 | 2,017,799 | 3,016,817 | 0 | 5,034,616 |
| Train S3 | 2,115,547 | 3,170,056 | 0 | 5,285,603 |
| Test S1 | 809,986 | 663,106 | 259,452 | 1,732,544 |
| Test S2 | 2,312,565 | 1,871,330 | 703,378 | 4,887,273 |
| Test S3 | 2,405,000 | 1,945,701 | 731,615 | 5,082,316 |

France exists only in test, so there is no labelled estimate of French accuracy.

## 3. Evolution through V6

| Experiment | Dev macro F0.5 | Candidate oracle | Retrieval time for 9,000 sampled S1 | Important change |
|---|---:|---:|---:|---|
| v1 | 0.89630 | 0.93896 | 187 s | Single lexical ranking |
| v2 | 0.89401 | 0.94591 | 43 s | Complementary name/address views |
| v3 | 0.90844 | 0.96185 | 51 s | Exact normalized whole-name rescue |
| v4 | 0.91345 | 0.96686 | 542 s | Compact-name character MinHash |
| v5 | 0.91973 | 0.96926 | Sharded | 100,000 fit groups |
| v6 | 0.92407 base decision; 0.92549 tuned country decision | 0.96926 | Reused v5 candidates | 63-leaf/1,000-tree LightGBM |

V4 raised the retrieval ceiling but was roughly 10.6 times slower than V3 in the recorded sample. Exact high-confidence anchor expansion raised v3 only from 0.90844 to 0.90916 and the candidate oracle to approximately 0.96436; it was not promoted.

## 4. Exact V6 configuration

```text
run                 model_v6_l63
fit S1 groups       100,000
development groups  10,000
holdout groups      10,000
split seed           20260928
retrieval strategy   v3
top-k                60
max reference DF     3,000
rare tokens/field    4
LightGBM trees       1,000
LightGBM leaves      63
data reused from     model_v5_100k
```

The original development split selected a global threshold of 0.65 with unique-target assignment. Later country-aware group decisions use separate link and entity-activation thresholds. France provisionally inherits the US thresholds because France has no labels; this is a heuristic, not evidence of French accuracy.

## 5. Current V6 blocking and retrieval

### 5.1 Normalization

`src/er/common.py` applies lowercase Unicode NFC normalization, converts non-letter/non-mark/non-number runs to spaces, and trims whitespace. It preserves Unicode letters and combining marks.

### 5.2 Canonical token document frequencies

For each country and each field (`name`, `address`), V6 calculates the number of canonical S1 records containing each distinct token. The frequency table is cached. Query tokens are joined to these frequencies and weighted as:

```text
weight(token) = 1 / ln(2 + document_frequency)
```

Tokens shorter than two characters or appearing in more than 3,000 canonical records are excluded. Up to four rare tokens per query/field are selected.

### 5.3 Target retrieval

For S2 and S3 independently and for name/address independently, the target files are unnested and joined to the selected query tokens within the same country. V2+ retains up to 128 preliminary hits per query/source/field by summed rarity weight and hit count.

### 5.4 Whole-name rescue

V3 builds a compact, sorted whole-name signature after dropping a small explicit corporate-suffix list. It exactly joins query and target signatures inside the same country. This rescues exact/reordered names that frequency cutoffs or preliminary ties would miss.

### 5.5 Lexical top-k

Preliminary evidence is aggregated. Candidate text is compared with DuckDB Jaro-Winkler on original and sorted-token name/address forms. V3 takes the union of approximately:

- 20 candidates ranked primarily by name;
- 20 ranked primarily by address;
- 20 ranked by combined evidence.

Overlaps mean the final number can be below 60. All surviving pairs—not the raw preliminary hits—are scored by the model and written as the final candidate set.

### 5.6 Implemented but not promoted

V4 creates compact-name trigrams and sixteen two-hash MinHash bands. A matching band becomes a preliminary retrieval signal. It improved the oracle modestly but was too slow for the V6 production deadline.

## 6. V6 matcher

V6 is one LightGBM binary classifier. It scores each candidate pair with 42 features:

- RapidFuzz ratio, token-sort, token-set, and partial ratio for name and address;
- Jaro-Winkler and normalized Levenshtein for name and address;
- exact-name/exact-address and missing-address flags;
- name/address token Jaccard and containment;
- numeric-token Jaccard, containment, conflict, and missingness;
- character-length and token-count ratios;
- rare-name/address weights and hit counts;
- retriever score and target-source flag;
- Latin accent-folded name/address ratios;
- query/target non-Latin flags;
- acronym equality;
- name/address token-multiset overlap.

The current `name_ascii_fold_ratio` is not transliteration. It strips combining accents only from Latin characters and preserves marks in other scripts. Consequently, it does not map a Devanagari spelling to a Latin spelling.

Retrieval score overwhelmingly dominates recorded feature gain. This creates dependence between the heuristic top-k ranker and classifier and suggests that richer independent evidence is needed.

## 7. Measured V6 results

### Development: 10,000 entities

```text
country-aware macro F0.5       0.9254869
base-decision macro F0.5       0.9240699
pair precision                 0.9772666
pair recall                    0.8513387
exact-set accuracy             0.6049
candidate oracle macro F0.5    0.9692646
candidate pair recall          0.9234673
average candidates/entity      41.8265
missing true candidate links   2,624
model false-negative links     5,097
model false-positive links       679
India macro F0.5               0.8958962
US macro F0.5                  0.9431516
```

### Previously opened holdout: 10,000 entities

```text
macro F0.5                     0.9237816
pair precision                 0.9737967
pair recall                    0.8584720
exact-set accuracy             0.6111
candidate oracle macro F0.5    0.9692859
candidate pair recall          0.9232508
average candidates/entity      41.7749
missing true candidate links   2,648
model false-negative links     4,883
model false-positive links       797
India macro F0.5               0.8935644
US macro F0.5                  0.9431333
India singleton accuracy       0.8471616
US singleton accuracy          0.9639640
```

This holdout was opened for the frozen V6 evaluation. It remains a useful historical benchmark but must not be repeatedly optimized against and then described as untouched. V7 needs a new locked final split.

## 8. Why the current system cannot score 0.99

The candidate oracle is the score obtained by a hypothetical perfect classifier that accepts every true retrieved pair and rejects every false retrieved pair. V6's holdout oracle is 0.9692859, so 0.99 is mathematically impossible with the current candidate set.

There are two distinct losses:

1. **Blocking loss:** 2,648 holdout true links never reach the classifier.
2. **Classification/decision loss:** V6 has 4,883 false-negative links total, so roughly 2,235 false negatives remain even after accounting for unretrieved links, plus 797 false positives. This arithmetic is diagnostic rather than a perfect entity-level decomposition.

India is the largest measured weakness, but India alone cannot solve the target. If India were perfect and the US stayed at 0.94313, the weighted holdout score would be only about 0.965. US, India, singleton decisions, retrieval, and classification must all improve.

## 9. Root limitations

### Retrieval limitations

1. Literal rare-token blocking fails when true pairs share no literal name/address token.
2. There is no Devanagari-to-Latin or other cross-script representation.
3. Joined/split tokens, severe misspellings, abbreviations, and aliases are weakly covered.
4. Address retrieval treats the address mainly as an unordered token string; it does not explicitly parse postal code, house/building number, unit, locality, street, or landmark.
5. V3 repeatedly scans and unnests the complete S2/S3 pools for every batch. Cached token frequencies do not constitute a persistent target inverted index.
6. Fixed top-60 pruning can remove weak but true candidates before the classifier sees them.
7. Retrieval evidence and classifier evidence are strongly correlated because retrieval score dominates the model.
8. Country equality is useful but can hide country-label errors and offers no learned France behavior.

### Model and decision limitations

1. One LightGBM model may share systematic blind spots across scripts, countries, and missing-field patterns.
2. Training negatives are produced by the current blocker; they may not include enough genuinely confusing hard negatives.
3. No transliterated string features, character TF-IDF cosine, learned alias evidence, or structured address components are present.
4. There are no query-level confidence features such as best-vs-second margin, score entropy, candidate count, or per-source competition.
5. A pair classifier does not directly model the all-or-empty singleton decision or the full set belonging to one S1 entity.
6. Country thresholds were tuned on the same development sample used throughout experiments.
7. France is unlabelled and distribution-shifted.

### Validation limitations

1. The historic holdout has been opened once.
2. Dev and historical holdout represent only US and India.
3. A candidate oracle measured on the present blocker says nothing about candidates a future blocker never generates.
4. Repeatedly choosing algorithms from one dev split can overfit even without fitting model weights to it.
5. A score of 0.998 from leakage, duplicate aliases across partitions, or ground-truth injection is invalid.

## 10. Rejected or constrained ideas

### Comparing ASCII/Unicode integer values

Reject. Code points identify characters; numeric distance between code points is not phonetic or semantic distance. Devanagari must be handled through native character patterns and a legitimate transliteration representation, not numeric code-point proximity.

### Blind all-to-all fuzzy comparison

Reject at full scale. The target pool contains roughly ten million test S2/S3 records. Use indexed blocking or approximate-nearest-neighbour methods with measured recall and bounded candidates.

### Merely adding XGBoost

Insufficient. An ensemble can reduce classifier errors only for pairs already retrieved. It cannot exceed a 0.9693 candidate oracle.

### Naive transitive anchor expansion

Deprioritize. The existing exact high-confidence expansion experiment produced negligible model improvement and a limited oracle increase.

### Larger top-k alone

Only test as an ablation. It increases memory/runtime and may lower precision without recovering pairs that never share a blocking key.

## 11. V7 candidate-generation design

V7 should union multiple independent retrieval channels and retain channel provenance:

1. V6 rare native name tokens.
2. V6 rare native address tokens.
3. Exact normalized whole-name signatures.
4. Native name character 2/3/4-grams using an indexed LSH or sparse TF-IDF route.
5. Native address character n-grams for targeted hard cases.
6. Transliterated name tokens and character n-grams.
7. Transliteration-variant keys, where permitted and auditable.
8. Postal/PIN plus house/building-number keys.
9. House/building number plus rare locality/street tokens.
10. Exact and near-exact numeric signatures.
11. Abbreviation and alias pairs learned only from fit-group positives.
12. Targeted rescue for queries with low first-stage evidence, small score margin, non-Latin/Latin script mismatch, or no candidate above a conservative confidence floor.

The union should be pruned by a learned or deterministic ranker that is evaluated separately from the final matcher. Never silently measure only the final top-k; report recall after each retrieval channel and after pruning.

### Persistent index/cache design

Hashing is useful as a lookup mechanism, not as fuzzy similarity. Build immutable indices such as:

```text
(split, country, source, field, representation, key_hash) -> target row IDs
```

Representations can include native token, native char n-gram/LSH band, transliterated token, transliterated char n-gram/LSH band, postal-house signature, and numeric signature. Store target normalized views once. Version every index by normalization configuration and input-file fingerprint.

The intended workflow is:

```text
raw targets -> normalized target views -> versioned indices
raw queries -> normalized query views -> index probes -> union -> candidate rank/prune
candidate pairs -> versioned pair features -> model A/B scores -> group decision
```

## 12. Devanagari and cross-script workstream

Use two complementary views:

1. **Native view:** Unicode normalization; script detection; character 2/3/4-grams; grapheme-aware comparisons where practical; token and compact-string similarities.
2. **Transliterated view:** deterministic transliteration to a common Latin representation, followed by token, edit-distance, Jaro-Winkler, and character n-gram features.

Transliteration is evidence, not truth. Different Latin spellings may represent the same Indic name, and different native strings can collapse to similar Latin forms. Always retain native features and require corroborating address/numeric evidence for ambiguous candidates.

Before selecting a transliteration package, verify its license and that it does not make external calls. Record the library/version or the exact in-repository mapping. No external business/name dictionary is allowed.

Required diagnostics:

- recall by query script and query-target script pair;
- India Latin-Latin, Devanagari-Devanagari, and cross-script subsets;
- collision rate of transliterated keys;
- recall gain and added candidates per retrieval channel;
- false-positive patterns introduced by transliteration;
- performance when address is absent.

## 13. V7 features

Add features only through ablation-tested groups:

### Name

- native character 2/3/4-gram Jaccard/containment/cosine;
- transliterated RapidFuzz/Jaro-Winkler/Levenshtein;
- transliterated token Jaccard/containment;
- native and transliterated character TF-IDF cosine;
- prefix/suffix and compact-string similarities;
- learned fit-only abbreviation/alias evidence;
- script-pair indicators and transliteration collision frequency.

### Address

- postal/PIN exact, prefix, missing, and conflict;
- house/building/unit number exact/conflict;
- structured numeric sequence overlap;
- locality/street/landmark token evidence learned without external lookup;
- native/transliterated character TF-IDF cosine;
- disagreement features that penalize an otherwise similar name.

### Retrieval/query context

- per-channel hit flags and ranks;
- number of independent channels supporting the pair;
- candidate count;
- best-vs-second margin per source;
- score/rank gaps and query-level entropy;
- target competition across S1 queries;
- S2/S3 corroboration for the same S1.

## 14. Dual-model ensemble

1. Train LightGBM and XGBoost on exactly the same group-disjoint fit rows and candidate labels.
2. Mine hard negatives: high-retrieval-score false pairs, same-name/different-address, same-address/different-name, numeric conflicts, cross-script collisions, and candidates competing for one target.
3. Do not let either model see dev/final labels.
4. Calibrate probabilities on a calibration subset carved from fit, or use out-of-fold fit predictions.
5. Tune a constrained blend on development:

```text
p = w * p_lightgbm + (1 - w) * p_xgboost
```

6. Compare both individual models, simple averages, calibrated blends, and a small stacking model using out-of-fold predictions only.
7. Tune link threshold, entity activation threshold, and unique-target policy on dev.
8. Freeze everything before the new final holdout is opened.

An ensemble is promoted only if it improves entity-level macro F0.5, not merely pair AUC.

## 15. Strict evaluation protocol and gates

The user-requested target is intentionally strict. Use the following no-exception gates.

### Split protocol

- Preserve the historical V6 split for apples-to-apples diagnostics.
- Create a new deterministic group-disjoint V7 fit/dev/final split.
- Lock the final IDs and their file hash before feature/model experiments.
- The researcher working on algorithms must not use final labels.
- Open the final split once for the selected frozen V7 candidate generator, feature set, model ensemble, and decision policy.

### Promotion gates

| Stage | Development requirement | New locked final requirement |
|---|---:|---:|
| Candidate oracle macro F0.5 | >= 0.998 | >= 0.998 |
| Candidate true-link recall | >= 0.995 | >= 0.995 |
| Final macro F0.5 | >= 0.998 aspirational promotion gate | >= 0.995 minimum; target >= 0.998 |
| Pair precision | >= 0.995 | >= 0.995 |
| Exact-set accuracy | report and improve materially | report and improve materially |
| India macro F0.5 | >= 0.995 | >= 0.995 |
| US macro F0.5 | >= 0.995 | >= 0.995 |

If candidate oracle is below 0.998, stop classifier tuning and return to retrieval. If the selected frozen pipeline scores below 0.995 on the new final split, do not call it V7 production. Never keep reopening the final split until it passes.

Because these thresholds are far above the present evidence, a failure to meet them is a valid experimental result. Do not fabricate feasibility.

## 16. Ordered experiment queue

1. Freeze/copy V6 metadata and do not alter active inference.
2. Create the new locked group split and record hashes.
3. Build an entity-level miss table for V6: blocking misses, classifier false negatives, false positives, singleton false activations, country/script/missing-address cohorts.
4. Measure V6 recall by each existing channel before and after top-k.
5. Add structured numeric/address blocking; measure marginal oracle gain and candidate cost.
6. Add native character n-gram retrieval only for blocker misses/hard cohorts; measure gain/cost.
7. Add deterministic transliterated views; measure cross-script recall and collision cost.
8. Learn aliases/abbreviations from fit positives only; apply minimum support and ambiguity filters; measure gain/cost.
9. Build the persistent target index after the winning normalizations/channels are fixed.
10. Tune candidate pruning to meet the 0.998 oracle gate with the smallest safe candidate budget.
11. Generate V7 features and hard negatives.
12. Train LightGBM and XGBoost with identical folds; compare individual and ensemble performance.
13. Add query/entity-level confidence and singleton decision features.
14. Run ablations. Every added component must report score change, oracle change, runtime, memory, average/p95 candidates, and country/script breakdown.
15. Freeze configuration and code commit/hash.
16. Open the new final split once.
17. Only if the gates pass, run full V7 test inference. Otherwise keep V6 as the fallback.

## 17. Research questions for the teammate

1. Which indexed character-retrieval method reaches >=0.998 oracle at acceptable scale: sparse char TF-IDF, MinHash/LSH, SimHash, BK-tree, or another auditable approach?
2. Can V4 MinHash be materialized once rather than recomputed/scanned per batch?
3. Which transliteration method is deterministic, offline, licensed appropriately, and accurate enough for Indian business names/addresses?
4. What fraction of blocking misses are cross-script versus misspelling, abbreviation, missing address, or top-k pruning?
5. How many true links are retrieved by postal/house-number keys that name channels miss?
6. Can fit-only alias learning generalize without leaking entity identities?
7. Does a learned candidate ranker outperform the current Jaro-Winkler top-k while preserving oracle recall?
8. Does XGBoost make errors sufficiently different from LightGBM to justify an ensemble?
9. Can query-level activation and margin features reduce Indian singleton false positives?
10. How should France be handled without labels while avoiding hard-coded US/India assumptions?

## 18. Deliverables expected from each V7 experiment

Every experiment must produce:

- immutable config JSON;
- input fingerprints and split ID hashes;
- candidate retrieval report;
- candidate oracle and pair recall;
- average, median, p95, and maximum candidates/query;
- dev macro F0.5 and per-country/per-script results;
- pair precision/recall, singleton accuracy, exact-set accuracy;
- false-positive/false-negative cohort table;
- wall time, peak memory, and disk size;
- model/feature importance;
- decision thresholds;
- one-paragraph conclusion: promote, reject, or investigate.

## 19. Immediate recommendation

Do not start by training two new classifiers. First raise and prove the candidate oracle. The highest-value sequence is structured numeric/address blocking, indexed native character retrieval, then cross-script transliteration. Only after candidate oracle reaches the strict gate should the LightGBM/XGBoost ensemble be trained and tuned.
