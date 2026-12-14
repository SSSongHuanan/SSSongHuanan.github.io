"""Recombine the original lists to study RRF offsets and observable repair decisions."""
from collections import defaultdict
from functools import lru_cache
import csv
import gzip
import numpy as np

from experiment import OUT, HASHES, SCENARIOS, load, neighbors, perturb, evaluate
from verify import scores

OFFSETS = (0, 10, 60, 100)
SYSTEMS = [f"k{k}" for k in OFFSETS] + ["repair", "any", "unique"]
BLOCKS = ["clean", "delete", "swap", "pooled"]


def rank_fusion(left, right, k):
    score = defaultdict(float)
    for ids in (left, right):
        for rank, did in enumerate(ids, 1):
            score[did] += 1 / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))[:100]


def read_runs():
    lists = defaultdict(dict)
    with gzip.open(OUT / "runs.tsv.gz", "rt", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row["dataset"], row["qid"], row["condition"], int(row["seed"])
            lists[key][row["method"]] = row["top100"].split()
    return lists


def routes(vocab):
    @lru_cache(None)
    def count(t):
        return len(set(neighbors(t)).intersection(vocab))

    def choose(tokens):
        # Only the observed strings and corpus vocabulary are available here.
        counts = [count(t) for t in tokens if t.isalpha() and len(t) >= 4 and t not in vocab]
        return {"any": any(counts), "unique": counts == [1]}
    return choose


def collection(name, runs, details):
    docs, queries, labels = load(name)
    choose = routes(set(t for tokens in docs.values() for t in tokens))
    # query x draw x system x [nDCG, recall, fraction routed to Repair]
    results = np.zeros((len(queries), len(SCENARIOS), len(SYSTEMS), 3))
    for q, qid in enumerate(sorted(queries)):
        for j, (condition, seed) in enumerate(SCENARIOS):
            key = name, qid, condition, seed
            orig = runs[key]
            observed, _ = perturb(queries[qid], *key)
            decision = choose(observed)
            ranks = {f"k{k}": rank_fusion(orig["word"], orig["char"], k) for k in OFFSETS}
            assert ranks["k60"] == orig["rrf"]
            ranks["repair"] = orig["repair"]
            for model, use in decision.items():
                ranks[model] = orig["repair" if use else "rrf"]
            for i, model in enumerate(SYSTEMS):
                ranking = ranks[model]
                ndcg, recall = evaluate(ranking, labels[qid])
                independent = scores(ranking, labels[qid])
                assert max(abs(a - b) for a, b in zip((ndcg, recall), independent)) < 1e-12
                route = int(decision.get(model, model == "repair"))
                results[q, j, i] = ndcg, recall, route
                details.writerow([*key, model, f"{ndcg:.10f}", f"{recall:.10f}", route])
    return results


def summarize(name, data, out):
    n = len(data)
    sample = np.random.default_rng(2026).integers(0, n, size=(10000, n))
    for cond in BLOCKS:
        include = [i for i, (c, _) in enumerate(SCENARIOS)
                   if c == cond or (cond == "pooled" and c != "clean")]
        means = data[:, include].mean(axis=1)
        for i, model in enumerate(SYSTEMS):
            delta = means[:, i, 0] - means[:, SYSTEMS.index("k60"), 0]
            ci = np.percentile(delta[sample].mean(axis=1), [2.5, 97.5])
            values = [*means[:, i, :].mean(axis=0), delta.mean(), *ci]
            out.writerow([name, cond, model, *[f"{v:.10f}" for v in values]])


def main():
    runs = read_runs()
    with (OUT / "extension.csv").open("w", encoding="utf8", newline="") as table, \
            gzip.open(OUT / "extension_trials.csv.gz", "wt", encoding="utf8", newline="") as trials:
        out, details = csv.writer(table, lineterminator="\n"), csv.writer(trials)
        out.writerow("dataset,condition,method,ndcg10,recall100,repair_share,delta_vs_k60,lo,hi".split(","))
        details.writerow("dataset,qid,condition,seed,method,ndcg10,recall100,use_repair".split(","))
        for name in HASHES:
            data = collection(name, runs, details)
            summarize(name, data, out)
            print(name, "input trials checked", data.shape[0] * data.shape[1])


if __name__ == "__main__":
    main()
