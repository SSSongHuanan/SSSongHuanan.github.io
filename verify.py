"""Recompute every score and macro-average from the saved ranks and BEIR qrels.

Usage: python verify.py  (standard library only, no network access)
"""

import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATASETS = {"scifact": (5183, 300), "nfcorpus": (3633, 323)}
NOISE_SEEDS = (11, 23, 37, 53, 71)
CONDITIONS = {"clean": (0,), "delete": NOISE_SEEDS, "swap": NOISE_SEEDS}
METHODS = ("word", "char", "rrf", "gate", "repair")
METRICS = ("ndcg10", "recall100")
TOL = 1e-8


def load_test(name):
    """Read only corpus IDs and test judgments from the original archive."""
    with ZipFile(ROOT / "data" / (name + ".zip")) as archive:
        with archive.open(name + "/corpus.jsonl") as stream:
            docs = {json.loads(line)["_id"] for line in stream}
        labels = defaultdict(dict)
        raw = archive.read(name + "/qrels/test.tsv").decode("utf-8")
        for row in csv.DictReader(raw.splitlines(), delimiter="\t"):
            query, doc = row["query-id"], row["corpus-id"]
            if doc not in docs or doc in labels[query]:
                raise ValueError(f"Missing or duplicate judged document: {name} {query} {doc}")
            labels[query][doc] = int(row["score"])
    if (len(docs), len(labels)) != DATASETS[name]:
        raise ValueError(f"Unexpected corpus or test split size: {name}")
    return docs, dict(labels)


def scores(ranking, labels):
    """Use raw nonnegative grades for DCG, and any positive grade for recall."""
    def dcg(grades):
        return math.fsum(grade / math.log2(i + 2) for i, grade in enumerate(grades))

    positive = {doc: grade for doc, grade in labels.items() if grade > 0}
    ideal = dcg(sorted(positive.values(), reverse=True)[:10])
    observed = dcg(positive.get(doc, 0) for doc in ranking[:10])
    hits = sum(doc in positive for doc in ranking[:100])
    return observed / ideal, hits / len(positive)


def check_scores(row, expected, where):
    for metric, value in zip(METRICS, expected):
        reported = float(row[metric])
        if not math.isclose(reported, value, rel_tol=0, abs_tol=TOL):
            raise ValueError(f"{where}: {metric} saved {reported}, recomputed {value}")


def require_complete(pending, label):
    if pending:
        raise ValueError(f"{len(pending)} missing {label} rows, including {min(pending)}")


def verify_runs(rows, data):
    pending = {
        (name, query, condition, seed, method)
        for name, (_, labels) in data.items()
        for condition, seeds in CONDITIONS.items()
        for query, seed, method in product(labels, seeds, METHODS)
    }
    groups = defaultdict(list)
    for line, row in enumerate(rows, 2):
        name, query = row["dataset"], row["qid"]
        condition, method = row["condition"], row["method"]
        key = (name, query, condition, int(row["seed"]), method)
        if key not in pending:
            raise ValueError(f"Run line {line}: unexpected or duplicate key {key}")
        pending.remove(key)
        docs, labels = data[name]
        ranking = row["top100"].split()
        if len(ranking) > 100 or len(set(ranking)) != len(ranking) or not docs.issuperset(ranking):
            raise ValueError(f"Run line {line}: invalid length, duplicate or unknown document in {key}")
        actual = scores(ranking, labels[query])
        check_scores(row, actual, f"Run line {line} {key}")
        groups[name, condition, method].append(actual)
    require_complete(pending, "run")
    # Every query has the same seed count within a condition, so each gets
    # equal weight in this mean over all query-seed pairs.
    return {
        key: tuple(math.fsum(values) / len(values) for values in zip(*pairs))
        for key, pairs in groups.items()
    }


def verify_summary(rows, means):
    pending = set(means)
    for line, row in enumerate(rows, 2):
        key = (row["dataset"], row["condition"], row["method"])
        if key not in pending:
            raise ValueError(f"Summary line {line}: unexpected or duplicate key {key}")
        pending.remove(key)
        check_scores(row, means[key], f"Summary line {line} {key}")
    require_complete(pending, "summary")


def main():
    data = {name: load_test(name) for name in DATASETS}
    results = ROOT / "results"
    with gzip.open(results / "runs.tsv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        means = verify_runs(csv.DictReader(stream, delimiter="\t"), data)
    with (results / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        verify_summary(csv.DictReader(stream), means)
    count = sum(len(labels) for _, labels in data.values())
    runs = count * sum(map(len, CONDITIONS.values())) * len(METHODS)
    print(f"PASS: {count} queries, {runs} rankings, {len(means)} summary rows. "
          f"Both metrics agree within {TOL:g}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as error:
        sys.exit(f"Verification failed: {error}")
