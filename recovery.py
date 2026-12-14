"""Diagnose candidate loss and changes in rank order. Run after experiment.py."""
import csv
from collections import Counter, defaultdict
from math import inf
from pathlib import Path

from experiment import HASHES, OUT, load
from extension import OFFSETS, read_runs, rank_fusion
from figures import Canvas, HexColor, label, line, symbol, INK, RUST, TEAL, RULE

ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(exist_ok=True)


def changes(runs):
    with (OUT / "rank_changes.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("dataset,k,trials,different_top1,different_order10,different_set100".split(","))
        for name in HASHES:
            counts = Counter()
            for key, r in runs.items():
                if key[0] != name:
                    continue
                counts["n"] += 1
                for k in OFFSETS:
                    ranking = rank_fusion(r["word"], r["char"], k)
                    if k == 60:
                        assert ranking == r["rrf"]
                    counts[k, 1] += ranking[:1] != r["rrf"][:1]
                    counts[k, 10] += ranking[:10] != r["rrf"][:10]
                    counts[k, 100] += set(ranking) != set(r["rrf"])
            for k in OFFSETS:
                w.writerow([name, k, counts["n"], *[counts[k, c] for c in (1, 10, 100)]])


def lost_queries(runs):
    d = "nfcorpus"
    _, _, labels = load(d)
    with (OUT / "edits.csv").open(encoding="utf8", newline="") as f:
        edits = {(r["dataset"], r["qid"], r["condition"], int(r["seed"])): r
                 for r in csv.DictReader(f)}
    subgroup = defaultdict(list)
    joint = Counter()
    for key, r in runs.items():
        name, q, cond, seed = key
        if name != d or cond == "clean":
            continue
        clean = runs[name, q, "clean", 0]["word"]
        if r["word"] or not clean:
            continue
        assert r["repair"] and r["rrf"] == r["char"]
        ranks = [next((i for i, doc in enumerate(ids, 1) if doc in labels[q]), inf)
                 for ids in [clean, r["rrf"], r["repair"]]]
        subgroup["all"].append(ranks)
        subgroup["restored" if edits[key]["restored"] == "1" else "other"].append(ranks)
        joint[ranks[1] <= 10, ranks[2] <= 10] += 1
    print("Top-ten hit by (RRF, Repair)", dict(joint))
    with (OUT / "recovery.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "trials", "cutoff", "clean_word", "rrf", "repair"])
        for group, records in subgroup.items():
            for cutoff in range(1, 101):
                w.writerow([group, len(records), cutoff,
                            *[sum(r[i] <= cutoff for r in records) for i in range(3)]])
    return subgroup["all"]


def plot(records):
    import math
    c = Canvas(str(ASSETS / "recovery.pdf"), pagesize=(240, 163), invariant=1)
    c.setTitle("First relevant document on NFCorpus trials losing the final word match")
    x = lambda r: 24 + math.log10(r) * 103
    y = lambda n: 26 + 112 * n / len(records)
    label(c, 0, 153, "At least one relevant document", 8.9, bold=True)
    for p in [0, .2, .4, .6, .8]:
        line(c, 24, y(p * len(records)), 230, y(p * len(records)))
        label(c, 20, y(p * len(records))-2.5, f"{p:.0%}", 7.2, align="right")
    for v in (1, 3, 5, 10, 20, 50, 100):
        line(c, x(v), 26, x(v), 132, "#a2b0b7" if v == 10 else RULE, .6 if v == 10 else .35)
        label(c, x(v), 15, str(v), 7.6, align="center")
    label(c, 127, 3, "Rank cutoff (log scale)", 8, align="center")
    for i, (title, color, pos) in enumerate([("Original Word", INK, 25),
                                             ("RRF", RUST, 112), ("Repair", TEAL, 168)]):
        counts = [sum(r[i] <= cutoff for r in records) for cutoff in range(1, 101)]
        if i == 0:
            c.setDash(2, 1.7)
        line(c, pos, 141, pos+12, 141, color, 1.4)
        label(c, pos+15, 138, title, 7.6, color, True)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(1.15 if i == 0 else 1.55)
        p = c.beginPath()
        p.moveTo(x(1), y(counts[0]))
        for k, n in enumerate(counts[1:], 2):
            p.lineTo(x(k), y(counts[k-2]))
            p.lineTo(x(k), y(n))
        c.drawPath(p)
        c.setDash()
        if i:
            symbol(c, x(10), y(counts[9]), color, i == 1)
            label(c, x(10)+6, y(counts[9])-10, f"{counts[9]}/{len(records)}", 7.6, color, True)
    c.save()


if __name__ == "__main__":
    runs = read_runs()
    changes(runs)
    plot(lost_queries(runs))
