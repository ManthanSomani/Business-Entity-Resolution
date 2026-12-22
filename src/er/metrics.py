"""The challenge's per-S1 macro F0.5, including singleton conventions."""
import csv
from pathlib import Path


def entity_score(truth, predicted):
    truth, predicted = set(truth), set(predicted)
    if not truth:
        return float(not predicted)
    tp = len(truth & predicted)
    return 1.25 * tp / (len(predicted) + 0.25 * len(truth))


def evaluate(truth, predicted):
    unknown = set(predicted) - set(truth)
    if unknown:
        raise ValueError(f"Predictions contain unknown S1 IDs: {list(unknown)[:3]}")
    if not truth:
        raise ValueError("Cannot evaluate zero S1 entities")
    tp = fp = fn = singletons = singleton_correct = exact = 0
    scores = []
    nonempty_scores = []
    for sid, values in truth.items():
        actual = set(values)
        guess = set(predicted.get(sid, ()))
        score = entity_score(actual, guess)
        scores.append(score)
        tp += len(actual & guess)
        fp += len(guess - actual)
        fn += len(actual - guess)
        exact += actual == guess
        if actual:
            nonempty_scores.append(score)
        else:
            singletons += 1
            singleton_correct += not guess
    return {
        "macro_f0_5": sum(scores) / len(scores),
        "entities": len(truth), "true_positive_links": tp,
        "false_positive_links": fp, "false_negative_links": fn,
        "pair_precision": tp / (tp + fp) if tp + fp else 0.0,
        "pair_recall": tp / (tp + fn) if tp + fn else 0.0,
        "singleton_entities": singletons,
        "singleton_accuracy": singleton_correct / singletons if singletons else None,
        "non_singleton_macro_f0_5": sum(nonempty_scores) / len(nonempty_scores) if nonempty_scores else None,
        "exact_set_accuracy": exact / len(truth),
    }


def read_match_sets(path, column="matched_entity_ids"):
    result = {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["source1_entity_id", column]:
            raise ValueError(f"Unexpected TSV header: {reader.fieldnames}")
        for row in reader:
            sid = row["source1_entity_id"]
            ids = row[column].split(",") if row[column] else []
            if sid in result or len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate S1 or repeated target for {sid}")
            result[sid] = set(ids)
    return result


def write_match_sets(path, ids, mapping, column="matched_entity_ids"):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["source1_entity_id", column])
        for sid in ids:
            writer.writerow([sid, ",".join(sorted(set(mapping.get(sid, ()))))])
