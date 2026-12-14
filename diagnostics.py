"""Explain the pooled comparison and check the routing decisions against saved runs."""
import csv
import gzip
import statistics as st
from collections import defaultdict

import numpy as np

from experiment import OUT, HASHES, load, Index, neighbors


def main():
    data = {}
    with (OUT / "edits.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("dataset", "qid", "condition", "seed"))
            data[key] = row
    with gzip.open(OUT / "runs.tsv.gz", "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rec = data[r["dataset"], r["qid"], r["condition"], r["seed"]]
            rec[r["method"]] = float(r["ndcg10"])
            rec[r["method"] + "_docs"] = r["top100"]
    for rec in data.values():
        assert rec["gate_docs"] == rec["rrf_docs" if rec["trigger"] == "1" else "word_docs"]
        assert rec["changed"] == "1" or rec["repair_docs"] == rec["word_docs"]
        if not rec["original"] and rec["condition"] != "clean":
            clean = data[rec["dataset"], rec["qid"], "clean", "0"]
            assert all(rec[m + "_docs"] == clean[m + "_docs"]
                       for m in ("word", "char", "rrf", "gate", "repair"))

    with (OUT / "diagnostics.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("dataset,subset,queries,draws,actual_edits,triggers,changed,collisions,"
                     "restored,empty_word,empty_repair,word,char,rrf,gate,repair,repair_minus_rrf,"
                     "clean_word_minus_word".split(","))
        for name in HASHES:
            rows = [r for r in data.values() if r["dataset"] == name]
            clean = {r["qid"]: r for r in rows if r["condition"] == "clean"}
            noisy = [r for r in rows if r["condition"] != "clean"]
            print(name, "median tokens", st.median(int(r["length"]) for r in clean.values()))
            groups = {cond: [r for r in rows if r["condition"] == cond]
                      for cond in ("clean", "delete", "swap")}
            groups.update(edited=noisy, eligible=[r for r in noisy if r["original"]],
                          one=[r for r in noisy if int(r["length"]) == 1],
                          two_three=[r for r in noisy if 2 <= int(r["length"]) <= 3],
                          four_plus=[r for r in noisy if int(r["length"]) >= 4],
                          restored=[r for r in noisy if r["restored"] == "1"],
                          missed=[r for r in noisy if r["restored"] == "0"],
                          collision=[r for r in noisy if r["in_vocab"] == "1"])
            for label, g in groups.items():
                if not g:
                    continue
                base = [name, label, len(set(r["qid"] for r in g)), len(g),
                        sum(bool(r["original"]) for r in g)]
                counts = [sum(r[k] == "1" for r in g)
                          for k in ("trigger", "changed", "in_vocab", "restored")]
                empty = [sum(not r[m + "_docs"] for r in g) for m in ("word", "repair")]
                avg = [st.mean(r[m] for r in g) for m in ("word", "char", "rrf", "gate", "repair")]
                avg.extend([avg[4] - avg[2], st.mean(clean[r["qid"]]["word"] - r["word"] for r in g)])
                out.writerow(base + counts + empty + [f"{v:.10f}" for v in avg])
            mixture(name, clean, noisy)
            if name == "nfcorpus":
                docs, _, _ = load(name)
                df = Index(docs, iter).df
                for qid, seed in [("PLAIN-1794", "23"), ("PLAIN-593", "23"), ("PLAIN-1950", "11")]:
                    r = data[name, qid, "delete", seed]
                    opts = sorted({(df[t], t) for t in neighbors(r["edited"]) if t in df}, key=lambda v: (-v[0], v[1]))
                    print(qid, r["original"], r["edited"], r["corrected"], opts[:5],
                          "RRF", r["rrf"], "repair", r["repair"])


def mixture(name, clean, noisy):
    """Sensitivity to mixing clean queries and attempted edits, with pairs intact."""
    groups = defaultdict(list)
    for r in noisy:
        groups[r["qid"]].append(r["repair"] - r["rrf"])
    x = np.array([(clean[q]["repair"] - clean[q]["rrf"], st.mean(groups[q]))
                  for q in sorted(clean)])
    a, b = x.mean(axis=0)
    ix = np.random.default_rng(2026).integers(0, len(x), (10000, len(x)))
    boot = x[ix].mean(axis=1)
    cross = (boot[:, 0] < 0) & (boot[:, 1] > 0)
    print(name, "repair - RRF, clean / noisy", a, b,
          "crossover" if a < 0 < b else "no interior reversal",
          -a / (b - a) if a < 0 < b else "", "negative-to-positive draws", cross.sum())
    with (OUT / (name + "_mixture.csv")).open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["p", "delta", "lo", "hi"])
        for p in np.linspace(0, 1, 101):
            ci = np.percentile(boot @ [1 - p, p], [2.5, 97.5])
            out.writerow([f"{v:.10f}" for v in (p, a * (1 - p) + b * p, *ci)])


if __name__ == "__main__":
    main()
