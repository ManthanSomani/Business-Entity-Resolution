import argparse
import csv
import io
import json
import math
import random
import re
import statistics
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict


FILES = {
    "train_s1": "student_resource/dataset/train/train_source1.tsv",
    "train_s2": "student_resource/dataset/train/train_source2.tsv",
    "train_s3": "student_resource/dataset/train/train_source3.tsv",
    "test_s1": "student_resource/dataset/test/test_source1.tsv",
    "test_s2": "student_resource/dataset/test/test_source2.tsv",
    "test_s3": "student_resource/dataset/test/test_source3.tsv",
}
GROUND_TRUTH = "student_resource/dataset/train/train_ground_truth.tsv"
WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(WORD_RE.findall(value))


def tokens(value: str) -> set[str]:
    return set(normalize(value).split())


def char_ngrams(value: str, n: int = 3) -> set[str]:
    compact = normalize(value).replace(" ", "")
    if not compact:
        return set()
    if len(compact) < n:
        return {compact}
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def percentiles(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    values.sort()
    result = {}
    for p in (0, 25, 50, 75, 90, 95, 99, 100):
        index = (len(values) - 1) * p / 100
        low = math.floor(index)
        high = math.ceil(index)
        if low == high:
            value = values[low]
        else:
            value = values[low] * (high - index) + values[high] * (index - low)
        result[f"p{p}"] = round(value, 2)
    result["mean"] = round(statistics.fmean(values), 2)
    return result


def reservoir_add(reservoir, item, seen, limit, rng):
    if len(reservoir) < limit:
        reservoir.append(item)
    else:
        slot = rng.randrange(seen)
        if slot < limit:
            reservoir[slot] = item


def profile_ground_truth(archive: zipfile.ZipFile, sample_size: int):
    rng = random.Random(20260926)
    match_hist = Counter()
    source_mix = Counter()
    target_prefix = Counter()
    unique_targets = set()
    repeated_targets = 0
    reservoir = []
    total_pairs = 0
    rows = 0
    match_counts = {}

    with io.TextIOWrapper(archive.open(GROUND_TRUTH), encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for row in reader:
            rows += 1
            s1 = row["source1_entity_id"]
            ids = [value for value in row["matched_entity_ids"].split(",") if value]
            match_counts[s1] = len(ids)
            match_hist[len(ids)] += 1
            prefixes = {value[:2] for value in ids}
            if not prefixes:
                source_mix["singleton"] += 1
            elif prefixes == {"S2"}:
                source_mix["S2_only"] += 1
            elif prefixes == {"S3"}:
                source_mix["S3_only"] += 1
            else:
                source_mix["both_S2_S3"] += 1
            for target in ids:
                total_pairs += 1
                target_prefix[target[:2]] += 1
                if target in unique_targets:
                    repeated_targets += 1
                else:
                    unique_targets.add(target)
                reservoir_add(reservoir, (s1, target), total_pairs, sample_size, rng)

    prefix_unique = Counter(target[:2] for target in unique_targets)
    return (
        {
            "rows": rows,
            "total_positive_pairs": total_pairs,
            "match_count_histogram": dict(sorted(match_hist.items())),
            "source_mix": dict(source_mix),
            "positive_pairs_by_target_source": dict(target_prefix),
            "unique_positive_targets_by_source": dict(prefix_unique),
            "repeated_target_assignments": repeated_targets,
            "max_matches_per_s1": max(match_hist) if match_hist else 0,
            "mean_matches_per_s1": round(total_pairs / rows, 4) if rows else 0,
        },
        match_counts,
        reservoir,
    )


def profile_source(
    archive: zipfile.ZipFile,
    label: str,
    path: str,
    sampled_ids: set[str],
    sampled_records: dict[str, dict[str, str]],
    train_match_counts: dict[str, int],
):
    rows = 0
    countries = Counter()
    missing_name = Counter()
    missing_address = Counter()
    missing_both = Counter()
    non_ascii_name = Counter()
    non_ascii_address = Counter()
    digit_name = Counter()
    digit_address = Counter()
    name_lengths = []
    address_lengths = []
    norm_name_hashes = set()
    norm_address_hashes = set()
    norm_combined_hashes = set()
    empty_norm_names = 0
    empty_norm_addresses = 0
    label_by_country = defaultdict(Counter)

    with io.TextIOWrapper(archive.open(path), encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for row in reader:
            rows += 1
            entity_id = row["entity_id"]
            name = row["business_name"]
            address = row["business_address"]
            country = row["country"]
            countries[country] += 1
            name_lengths.append(len(name))
            address_lengths.append(len(address))
            if not name.strip():
                missing_name[country] += 1
            if not address.strip():
                missing_address[country] += 1
            if not name.strip() and not address.strip():
                missing_both[country] += 1
            if any(ord(char) > 127 for char in name):
                non_ascii_name[country] += 1
            if any(ord(char) > 127 for char in address):
                non_ascii_address[country] += 1
            if any(char.isdigit() for char in name):
                digit_name[country] += 1
            if any(char.isdigit() for char in address):
                digit_address[country] += 1

            norm_name = normalize(name)
            norm_address = normalize(address)
            empty_norm_names += not bool(norm_name)
            empty_norm_addresses += not bool(norm_address)
            if norm_name:
                norm_name_hashes.add(hash(norm_name))
            if norm_address:
                norm_address_hashes.add(hash(norm_address))
            norm_combined_hashes.add(hash((norm_name, norm_address, country)))

            if entity_id in sampled_ids:
                sampled_records[entity_id] = {
                    "name": name,
                    "address": address,
                    "country": country,
                }
            if label == "train_s1":
                count = train_match_counts.get(entity_id)
                if count is not None:
                    label_by_country[country]["rows"] += 1
                    label_by_country[country]["singletons"] += count == 0
                    label_by_country[country]["positive_pairs"] += count

            if rows % 250000 == 0:
                print(f"{label}: {rows:,} rows", flush=True)

    result = {
        "rows": rows,
        "countries": dict(countries),
        "missing_name_by_country": dict(missing_name),
        "missing_address_by_country": dict(missing_address),
        "missing_both_by_country": dict(missing_both),
        "non_ascii_name_by_country": dict(non_ascii_name),
        "non_ascii_address_by_country": dict(non_ascii_address),
        "digit_name_by_country": dict(digit_name),
        "digit_address_by_country": dict(digit_address),
        "name_length": percentiles(name_lengths),
        "address_length": percentiles(address_lengths),
        "unique_normalized_name_hashes": len(norm_name_hashes),
        "unique_normalized_address_hashes": len(norm_address_hashes),
        "unique_normalized_name_address_country_hashes": len(norm_combined_hashes),
        "empty_normalized_names": empty_norm_names,
        "empty_normalized_addresses": empty_norm_addresses,
    }
    if label_by_country:
        result["training_labels_by_country"] = {
            country: dict(counts) for country, counts in label_by_country.items()
        }
    return result


def summarize_positive_sample(pairs, records):
    metrics = Counter()
    continuous = defaultdict(list)
    available = 0
    by_country = Counter()

    for s1, target in pairs:
        left = records.get(s1)
        right = records.get(target)
        if left is None or right is None:
            continue
        available += 1
        by_country[left["country"]] += 1
        left_name = normalize(left["name"])
        right_name = normalize(right["name"])
        left_address = normalize(left["address"])
        right_address = normalize(right["address"])
        name_tokens_left = tokens(left["name"])
        name_tokens_right = tokens(right["name"])
        address_tokens_left = tokens(left["address"])
        address_tokens_right = tokens(right["address"])
        name_chars_left = char_ngrams(left["name"])
        name_chars_right = char_ngrams(right["name"])
        address_chars_left = char_ngrams(left["address"])
        address_chars_right = char_ngrams(right["address"])

        name_token_j = jaccard(name_tokens_left, name_tokens_right)
        address_token_j = jaccard(address_tokens_left, address_tokens_right)
        name_char_j = jaccard(name_chars_left, name_chars_right)
        address_char_j = jaccard(address_chars_left, address_chars_right)
        continuous["name_token_jaccard"].append(name_token_j)
        continuous["address_token_jaccard"].append(address_token_j)
        continuous["name_char3_jaccard"].append(name_char_j)
        continuous["address_char3_jaccard"].append(address_char_j)

        metrics["same_country"] += left["country"] == right["country"]
        metrics["exact_normalized_name"] += bool(left_name) and left_name == right_name
        metrics["exact_normalized_address"] += bool(left_address) and left_address == right_address
        metrics["exact_name_or_address"] += (
            (bool(left_name) and left_name == right_name)
            or (bool(left_address) and left_address == right_address)
        )
        metrics["any_name_token_overlap"] += bool(name_tokens_left & name_tokens_right)
        metrics["any_address_token_overlap"] += bool(address_tokens_left & address_tokens_right)
        metrics["any_name_or_address_token_overlap"] += bool(
            (name_tokens_left & name_tokens_right) or (address_tokens_left & address_tokens_right)
        )
        left_digits = {token for token in address_tokens_left if any(c.isdigit() for c in token)}
        right_digits = {token for token in address_tokens_right if any(c.isdigit() for c in token)}
        metrics["shared_address_number_token"] += bool(left_digits & right_digits)

        for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            metrics[f"name_char3_ge_{threshold}"] += name_char_j >= threshold
            metrics[f"address_char3_ge_{threshold}"] += address_char_j >= threshold
            metrics[f"either_char3_ge_{threshold}"] += max(name_char_j, address_char_j) >= threshold

    rates = {
        key: round(value / available, 4) if available else 0 for key, value in metrics.items()
    }
    distributions = {key: percentiles([round(v * 10000) for v in values]) for key, values in continuous.items()}
    for summary in distributions.values():
        for key in list(summary):
            summary[key] = round(summary[key] / 10000, 4)
    return {
        "requested_pairs": len(pairs),
        "available_pairs": available,
        "sample_by_s1_country": dict(by_country),
        "rates": rates,
        "similarity_distributions": distributions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("output")
    parser.add_argument("--positive-sample", type=int, default=100000)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    sampled_records = {}
    with zipfile.ZipFile(args.archive) as archive:
        print("Profiling ground truth", flush=True)
        ground_truth, train_match_counts, sampled_pairs = profile_ground_truth(
            archive, args.positive_sample
        )
        sampled_ids = {value for pair in sampled_pairs for value in pair}

        source_profiles = {}
        for label, path in FILES.items():
            print(f"Profiling {label}", flush=True)
            source_profiles[label] = profile_source(
                archive,
                label,
                path,
                sampled_ids,
                sampled_records,
                train_match_counts,
            )

    positive_sample = summarize_positive_sample(sampled_pairs, sampled_records)
    result = {
        "ground_truth": ground_truth,
        "sources": source_profiles,
        "positive_pair_sample": positive_sample,
    }
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
