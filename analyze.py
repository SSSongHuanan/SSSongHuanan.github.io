"""Aggregate rankings and compute paired query bootstrap intervals offline."""

import csv
import gzip
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SIZES = {"scifact": 300, "nfcorpus": 323}
NOISE = (11, 23, 37, 53, 71)
SEEDS = {"clean": (0,), "delete": NOISE, "swap": NOISE}
METHODS = ("word", "char", "rrf", "gate", "repair")
PAIRS = [(m, "word") for m in METHODS[1:]] + [
    ("repair", "gate"), ("repair", "rrf"), ("gate", "rrf")
]
METRICS = ("ndcg10", "recall100")


def load():
    data = {dataset: {} for dataset in SIZES}
    with gzip.open(RESULTS / "runs.tsv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            dataset, condition, method = row["dataset"], row["condition"], row["method"]
            seed, qid = int(row["seed"]), row["qid"]
            key = condition, method, seed, qid
            if seed not in SEEDS[condition] or method not in METHODS or key in data[dataset]:
                raise ValueError(f"Invalid or duplicate key: {dataset} {key}")
            scores = tuple(float(row[m]) for m in METRICS)
            if not all(0 <= x <= 1 for x in scores):
                raise ValueError(f"Invalid scores: {scores}")
            data[dataset][key] = scores
    return data


def compare(dataset, condition, means, samples):
    """Each query contributes once, even when ten edited draws are available."""
    for method, reference in PAIRS:
        delta = means[method] - means[reference]
        draws = delta[samples].mean(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        wins = np.count_nonzero(delta > 1e-9)
        losses = np.count_nonzero(delta < -1e-9)
        yield (dataset, condition, method, reference, delta.mean(), low, high,
               wins, len(delta) - wins - losses, losses)


def write(name, header, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(f"{v:.10f}" if isinstance(v, (float, np.floating)) else v for v in row)


def main():
    per_seed, summary, paired = [], [], []
    for dataset, runs in load().items():
        qids = sorted({key[-1] for key in runs})  # lexicographic string order
        n = len(qids)
        if n != SIZES[dataset]:
            raise ValueError(f"Unexpected number of queries for {dataset}: {n}")
        # Restart the generator in each collection and reuse draws across contrasts.
        samples = np.random.default_rng(2026).integers(0, n, size=(10_000, n))
        means = {}
        for condition, seeds in SEEDS.items():
            means[condition] = {}
            for method in METHODS:
                # Three axes: seed, query, metric. Missing runs raise a KeyError.
                scores = np.array([[runs[condition, method, s, q] for q in qids] for s in seeds])
                means[condition][method] = scores[:, :, 0].mean(axis=0)
                macro = scores.mean(axis=1)
                for seed, values in zip(seeds, macro):
                    per_seed.append((dataset, condition, seed, method, *values))
                sd = macro.std(axis=0, ddof=1) if len(seeds) > 1 else ("", "")
                summary.append((dataset, condition, method, *macro.mean(axis=0), *sd))
        means["edited"] = {m: (means["delete"][m] + means["swap"][m]) / 2 for m in METHODS}
        for condition, values in means.items():
            paired.extend(compare(dataset, condition, values, samples))
    write("seeds.csv", ("dataset", "condition", "seed", "method", *METRICS), per_seed)
    write("summary.csv", ("dataset", "condition", "method", *METRICS,
                          "sd_ndcg10", "sd_recall100"), summary)
    write("paired.csv", ("dataset", "condition", "method", "reference", "delta",
                         "lo", "hi", "wins", "ties", "losses"), paired)


if __name__ == "__main__":
    main()
