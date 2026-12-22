# Strict V7 Research Prompt

Copy the prompt below into a separate research chat or give it directly to a teammate together with the handoff archive.

---

You are the V7 research engineer for a large-scale business entity-resolution system. Read `V7_HANDOFF.md`, `README.md`, `EXPERIMENTS.md`, the entire `src/er/` package, tests, run configurations, and metric reports before recommending or changing anything.

## Objective

Design and validate V7 to target entity-level macro F0.5 >= 0.99. The strict promotion gates are:

- candidate oracle macro F0.5 >= 0.998 on development and a new locked group-disjoint final split;
- candidate true-link recall >= 0.995 on both;
- final development macro F0.5 >= 0.998;
- final locked-split macro F0.5 >= 0.995, with >=0.998 as the target;
- pair precision >= 0.995;
- India and US macro F0.5 each >= 0.995.

If the blocker fails its gate, stop model tuning and improve retrieval. If the frozen pipeline fails the final gate, report failure honestly. Never weaken or redefine the metric to claim success.

## Current evidence

V6 uses V3 retrieval plus one LightGBM model. Development macro F0.5 is approximately 0.92549 after country-aware decision tuning. The previously opened holdout is 0.92378. Holdout pair precision is 0.97380 and recall 0.85847. Its candidate oracle is only 0.96929 with 0.92325 true-link recall, so 0.99 is impossible with the current candidates. India holdout macro is 0.89356 and US is 0.94313. There are 2,648 true holdout links missing from candidates, 4,883 total model false-negative links, and 797 false-positive links.

## Constraints

1. Use only supplied challenge records and labels. No external business lookup, registry, geocoder, map, identity API, web-derived business data, or pretrained identity database.
2. Offline open-source algorithmic libraries may be proposed only after verifying license, deterministic behavior, no external calls, and challenge compliance.
3. Preserve Unicode and every script.
4. Never use ASCII/Unicode integer distance as linguistic similarity.
5. Prevent leakage: split by S1 entity group; learn aliases only from fit positives; do not inject truth into candidates; do not tune on the final split.
6. The historic holdout has already been opened and cannot be called untouched for V7. Create and lock a new final split.
7. Optimize the exact entity-level macro F0.5 implementation, including singletons.
8. Maintain a fully auditable candidate file containing exactly the pairs scored by the matcher.
9. Keep V6 inference and its artifacts unchanged. Implement V7 under separate run/cache/output names.
10. Scale assumptions: approximately 1.73M test S1 queries and 9.97M test S2/S3 targets. Do not propose unbounded all-to-all comparison.

## Required work

### A. Diagnose before proposing

Produce a measured error taxonomy for blocking misses, classifier false negatives, false positives, and singleton false activations. Break it down by country, script pair, source, address missingness, token overlap, numeric evidence, and whether the true pair was removed by preliminary blocking or final top-k pruning.

### B. Improve candidate generation

Evaluate a union of independent indexed channels:

- existing rare native name/address token retrieval;
- exact normalized whole-name signatures;
- native character 2/3/4-gram retrieval;
- transliterated name/address tokens and n-grams;
- postal/PIN plus house/building-number signatures;
- structured numeric address evidence;
- aliases/abbreviations learned only from fit positives;
- targeted rescue for non-Latin/cross-script/low-margin/hard queries.

Compare sparse character TF-IDF, materialized MinHash/LSH, SimHash, BK-tree, or other auditable methods. For every channel report marginal true-link recall, marginal candidate count, collisions, runtime, memory, and per-country/script effect. Design persistent, fingerprinted target indices so S2/S3 are normalized/indexed once rather than rescanned for every batch.

### C. Improve matching features

Test native and transliterated edit/Jaro-Winkler/RapidFuzz similarities, native/transliterated char TF-IDF cosine, character n-gram overlap, structured postal/house/unit conflicts, fit-only alias evidence, retrieval-channel provenance, best-vs-second margins, rank gaps, candidate counts, entropy, source corroboration, and target competition. Use ablations; do not add features merely because they sound plausible.

### D. Dual-model ensemble

Train LightGBM and XGBoost on identical group-disjoint folds with deliberately mined hard negatives. Compare individual models, a calibrated weighted blend, and small out-of-fold stacking. Tune entity link threshold, entity activation threshold, and target uniqueness on development only. Promote only on entity-level macro F0.5.

### E. Validation discipline

Create a deterministic new fit/dev/final split, save the IDs and fingerprints, and hide final labels until the candidate generator, model, blend, and decision configuration are frozen. Report candidate oracle separately from classifier performance. Include exact-set accuracy, singleton accuracy, pair precision/recall, country/script cohorts, candidate-count distribution, runtime, memory, and disk.

## Response format

Return:

1. A verified description of the existing code path with file/line references.
2. A quantified error taxonomy—not guesses.
3. A prioritized experiment table containing hypothesis, code change, expected benefit, risk, compute cost, metric, and rejection condition.
4. A proposed persistent index schema and cache invalidation/fingerprinting scheme.
5. A leakage-proof split and model-selection protocol.
6. Pseudocode or concrete patches for the first highest-value experiment.
7. Commands to run a small diagnostic, a development experiment, and the frozen final evaluation.
8. An explicit list of claims that remain unverified.

Be adversarial about the 0.99 target. Do not promise it. Demonstrate whether it is feasible. A local score is valid only when the exact macro metric, entity-disjoint data, candidate-generation rules, and frozen evaluation protocol are all correct.

---
