"""Decompose pooled Repair minus RRF by list availability and edited-token outcome.

Each trial gets equal weight. Contributions always divide by all attempted draws
in that collection. The two partitions overlap and must be interpreted separately.
Within a partition, query counts can overlap across groups. Empty means are blank.
"""
import csv
import gzip
from collections import defaultdict
from math import fsum
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results"
STATES = ("nonempty", "empty")
TRANSITIONS = [a + "_to_" + b for a in STATES for b in STATES]
OUTCOMES = ["indexed", "restored", "uncorrected", "miscorrected", "no_edit"]


def key(row):
    return tuple(row[k] for k in ("dataset", "qid", "condition", "seed"))


def outcome(row):
    if not row["original"]:
        return "no_edit"
    if row["in_vocab"] == "1":
        return "indexed"
    if row["restored"] == "1":
        return "restored"
    return "uncorrected" if row["edited"] == row["corrected"] else "miscorrected"


def summarize(writer, name, axis, group, rows, denominator):
    # Each record stores the query ID, five scores and a flag for empty Repair.
    n = len(rows)
    gap = fsum(r[4] - r[3] for r in rows)
    values = [fsum(r[i] for r in rows) for i in range(1, 6)] + [gap]
    writer.writerow([name, axis, group, n, len({r[0] for r in rows}),
                     *[f"{v/n:.10f}" if n else "" for v in values],
                     f"{gap/denominator:.10f}", sum(r[6] for r in rows)])


def main():
    runs = defaultdict(dict)
    with gzip.open(OUT / "runs.tsv.gz", "rt", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            runs[key(row)][row["method"]] = float(row["ndcg10"]), bool(row["top100"].strip())
    groups = defaultdict(lambda: defaultdict(list))
    with (OUT / "edits.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            name, qid, condition, seed = key(row)
            if condition == "clean":
                continue
            clean, before = runs[name, qid, "clean", "0"]["word"]
            scores = runs[name, qid, condition, seed]
            word, after = scores["word"]
            transition = STATES[not before] + "_to_" + STATES[not after]
            record = (qid, clean, word, scores["rrf"][0], scores["repair"][0],
                      scores["char"][0], not scores["repair"][1])
            g = groups[name]
            g["attempted"].append(record)
            g[transition].append(record)
            g[outcome(row)].append(record)
            if row["original"]:
                g["actual"].append(record)
    with (OUT / "breakdown.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("dataset,partition,group,trials,distinct_qids,word_clean_ndcg10,"
                        "word_ndcg10,rrf_ndcg10,repair_ndcg10,trigram_ndcg10,"
                        "repair_minus_rrf,contribution_all_attempts,empty_repair".split(","))
        for name, g in groups.items():
            count = len(g["attempted"])
            for axis, labels in [("total", ["attempted", "actual"]),
                                 ("word_list", TRANSITIONS), ("edited_token", OUTCOMES)]:
                for label in labels:
                    summarize(writer, name, axis, label, g[label], count)


if __name__ == "__main__":
    main()
