# Business Entity Resolution · Submission methodology

**Team Name:** ZeroCivicSense<br>
**Team Members:** Manthan Somani (Team Leader) and Charchit Sharma (Team Member)<br>
**Submission Date:** 2 October 2026<br>
**Best submission:** `model_v6_l63`, leaderboard score 0.918 (submitted 27 September 2026).

---

## 1. Executive Summary

We resolve each canonical Source 1 business to zero or more Source 2/3 records
using country-constrained lexical blocking followed by a supervised LightGBM
classifier. Complementary name/address candidate rankings and whole-name rescue
retain useful alternatives, while development-tuned thresholds and global target
uniqueness favor precision. The frozen V6 model achieves development macro F0.5
of 0.925487 and a recorded leaderboard score of 0.918.

## 2. Methodology

### 2.1 Problem Analysis

Training contains 2,206,821 S1 records and 10,320,219 S2/S3 records; test contains
1,732,544 S1 records and 9,969,589 S2/S3 records. Names and addresses exhibit
reordering, abbreviations, punctuation changes, legal suffix variation, missing
components and typographical noise. Missing addresses require useful name-only
retrieval. Business IDs are used for joins, deterministic partitioning, ordering
and tie-breaking, never as classifier features.

France occurs in test but has no labeled training examples. Country strings are
used as open-set blocking labels, without filtering France out. Unicode letters,
combining marks and digits are retained by NFC/lowercase normalization; punctuation
is replaced with spaces. Preserving Unicode does not solve transliteration or
cross-script matching.

### 2.2 Solution Strategy

**Approach Type:** Blocking + supervised pair classifier + entity-level decisions.<br>
**Core Innovation:** A union of complementary lexical candidate views with
whole-name signature rescue, followed by 42 transparent similarity/evidence
features and separately tuned link/activation thresholds.

S1 groups are deterministically ordered by MD5 of ID concatenated with seed
20260928, then partitioned into 100,000 fitting, 10,000 development, and 10,000
holdout entities. Positive links remain with their S1 group. Training uses only
fit-group labels; early stopping and decisions use development labels. The V6
holdout was evaluated once after freezing. Earlier small experiments used a
different split; V1 opened its own holdout, which was not the V6 decision target.

Retrieval searches all target records, including distractors. Token frequencies
come from unlabeled S1 text of the corresponding train/test split, including
held-out text during training; this is a transductive unsupervised representation.
Ground-truth positives are never inserted into validation/test candidate sets.

## 3. Candidate Generation (Blocking)

- **Blocking keys used:** Same-country rare tokens from normalized name and
  address, plus a same-country whole-name signature. Tokens must have at least
  two characters; up to four tokens per field are chosen by increasing S1 document
  frequency, excluding tokens with frequency above 3,000.
- **Weighted token retrieval:** Evidence weight is `1 / ln(2 + document_frequency)`.
  For each source and field, at most 128 hits per query survive the preliminary
  weighted-overlap ranking. Exact whole-name signatures independently rescue
  candidates: remove the explicit company-suffix list in `retrieval.py`, sort and
  concatenate tokens, and require at least four signature characters.
- **Final lexical filtering:** Compare original and token-sorted names/addresses
  with Jaro-Winkler similarity. Union the top 20 name-ranked, top 20 address-ranked
  and top 20 combined-ranked records, with deterministic target-ID tie-breaking.
  Overlap between views gives at most 60 candidates per S1 entity.
- **Candidate pairs generated:** **72,501,565** across **1,732,544** test S1 rows;
  103 rows have empty candidate lists. These are the final candidates actually
  scored by the classifier, not the earlier raw token hits.
- **How recall was assessed:** Complementary views and signature rescue reduce
  losses, but do not guarantee perfect recall. Development blocking pair recall
  is 0.923467 and oracle macro F0.5 is 0.969265; holdout values are 0.923251 and
  0.969286. Heavy corruption and cross-script variants remain limitations.

Production uses the V3 retriever. Experimental V4 character-MinHash retrieval and
anchor expansion remain in the source for transparency but are not used in V6.

## 4. Matching Model

**Features used (42 total):**

- Name/address fuzzy ratios, token-sort and token-set ratios, partial ratios,
  Jaro-Winkler and normalized Levenshtein similarities.
- Exact agreement, token Jaccard and containment, character-length and token-count
  ratios, and multiset overlap.
- Address-number overlap, conflict and missing-number indicators; missing target
  address indicator.
- Rare-token weights/hit counts, lexical retrieval score, and source-3 indicator.
- Latin-accent-folded ratios, non-Latin indicators and name acronym equality.

**Model type:** Binary LightGBM gradient-boosted tree classifier, trained from
scratch on supplied challenge labels; 1,000 trees, at most 63 leaves per tree,
learning rate 0.06, minimum child samples 50, L2 regularization 2.0,
column fraction 0.9, seed 20260928, deterministic/column-wise training. Early
stopping patience is 40 on development binary log loss; the saved model used all
1,000 iterations. The tree model is far below the 8-billion-parameter ceiling;
it is not a neural checkpoint or an external entity-resolution service.

**Threshold selection method:** Development entity-macro F0.5, including singleton
entities. An initial threshold/uniqueness sweep selected 0.65 with unique targets.
A subsequent coordinate search selected country-specific link and activation
cutoffs:

| Country | Pair link threshold | Entity activation threshold |
| --- | ---: | ---: |
| India | 0.59 | 0.59 |
| US | 0.63 | 0.72 |
| France | 0.63 | 0.72 |

During production inference an S1 entity is activated when its maximum candidate
probability reaches the activation threshold; pairs above its link threshold are
retained. Across all batches, a target is assigned to the highest-probability
retained S1, breaking ties by descending S1 ID. Each S1 may have many targets.
France provisionally reuses US thresholds without French validation. Unknown
countries fall back to the base 0.65 threshold.

Evaluation caveat: historical development tuning and saved holdout evaluation
resolve target competition before entity activation; production applies
activation before final global uniqueness. They also evaluate only sampled S1
groups, whereas full inference competes across all S1 records. The validation
figures below describe that historical protocol and are not exact full-test
performance estimates. Production code/settings are preserved unchanged to
reproduce the submitted file.

## 5. Results & Error Analysis

| Measurement | Value |
| --- | ---: |
| Development macro F0.5, base decision | 0.924070 |
| Development macro F0.5, tuned country decision | 0.925487 |
| Frozen holdout macro F0.5 | 0.923782 |
| Holdout pair precision | 0.973797 |
| Holdout pair recall | 0.858472 |
| Holdout US macro F0.5 | 0.943133 |
| Holdout India macro F0.5 | 0.893564 |
| Recorded leaderboard score | 0.918 |
| Final test matching links | 5,315,498 |
| Test S1 rows with no predicted matches | 124,594 |

Scores are calculated per S1 entity and averaged, using beta=0.5; empty truth and
empty prediction receive 1, while false matches for a singleton receive 0.
Test labels are unavailable. The leaderboard score is the result recorded in the
workspace experiment log and confirmed as the team's best submission, not a
locally recomputed test score.

**Common false positives (wrong merges):** Similar names or overlapping addresses
can merge distinct businesses, especially when other fields are missing. Country
activation thresholds and unique-target assignment address this risk. The
reported holdout contains 797 false-positive links; these error categories are
qualitative mechanisms, not a separately quantified labeling study.

**Common false negatives (missed matches):** Heavy spelling corruption,
abbreviation/concatenation and cross-script variants can prevent token overlap
or rank below the final candidate cap. The holdout blocking stage misses 2,648
true links; classification/decisions add further misses, giving 4,883 total
false-negative links. France generalization is unmeasured, and its transferred
thresholds remain provisional.

## 6. Conclusion

The submission combines auditable lexical blocking with a compact supervised
matcher and development-tuned decisions. Precision is strong, but blocking
recall and unseen-country generalization limit performance. The archive preserves
the exact submitted outputs and frozen model, along with data-to-output and
from-scratch training instructions.

## Appendix

### A. Original submission layout

The following paths describe the private competition ZIP. In this repository the corresponding files are in [src](src/), [tests](tests/), [runs](runs/) and [reports](reports/). The original package placed its source in `code/business_entity_resolution/src/`. `src/reproduce.py` accepts
the original organizer ZIP or extracted dataset directory, prepares data, runs
blocking and frozen inference, and audits both regenerated TSV files; `--retrain`
adds fitting and development tuning. `src/er/` contains all pipeline stages;
`src/tests/` contains regression tests; `src/validate_submission.py` is the organizer
validator. Exact commands and pinned dependencies are in `README.md` and
`requirements.txt`. The model/settings are in `runs/model_v6_l63/`.

The ZIP contains `output/matching_results.tsv` and `output/candidate_pairs.tsv`
as byte-preserved copies of the verified V6 submission. SHA-256 digests, original
provenance, evaluation reports and packaging verification are under the code
folder's `metadata/`. Raw organizer data and disposable inference intermediates
are excluded; they are regenerated from supplied inputs. A fresh full-file audit
checks S1 coverage, ID validity, duplicates and match containment. Full training
and all 87 inference batches were not rerun during packaging.

### B. Additional Results

The full audit finds exactly 1,732,544 rows in each TSV, zero missing/unknown or
duplicated S1 IDs, zero unknown targets, zero repeated links and zero matches
outside their candidate lists. The model SHA-256 is
`4b179db866a901a8417a98b7c957c6c51f4404ee50f673afa8aa50015379ac95`.

### C. Fair Play, Model Provenance and Licenses

The pipeline uses only organizer-provided business records and labels. There are
no external business databases, geocoding calls, entity lookup services, external
data augmentation, pretrained models or hosted model APIs in the pipeline.
The suffix list is an explicit text-normalization rule rather than a business
identity dictionary. Historical cloud workers ran this same local inference code
on supplied data; they were compute workers, not external entity-lookup services.

The model was trained from scratch using **LightGBM 4.7.0 (MIT license)**. Its
upstream MIT notice is included in `licenses/LightGBM-MIT.txt`, alongside available
dependency notices. The 1,000-tree model's structure is inspectable in `model.txt`.
Software licensing and model provenance are disclosed for organizer review; this
document does not claim organizer preapproval. No third-party pretrained model
license applies. The pinned local environment differs from the historical cloud
requirements; both are recorded in the package, as explained in the README.
