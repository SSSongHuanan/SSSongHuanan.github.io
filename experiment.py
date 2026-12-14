"""Reproduce an edit-robustness diagnostic on the two BEIR test splits."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import re
import string
import urllib.request
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "results"
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"
HASHES = {
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
}
SEEDS = (11, 23, 37, 53, 71)
SCENARIOS = [("clean", 0)] + [(c, s) for c in ("delete", "swap") for s in SEEDS]


def tokenize(text):
    return re.findall("[a-z0-9]+", text.lower())


def trigrams(words):
    for word in words:
        padded = "^" + word + "$"
        for i in range(len(word)):
            yield padded[i:i + 3]


def load(name):
    path = DATA / (name + ".zip")
    DATA.mkdir(exist_ok=True)
    content = path.read_bytes() if path.exists() else urllib.request.urlopen(
        URL + path.name, timeout=120).read()
    if hashlib.sha256(content).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    if not path.exists():
        path.write_bytes(content)
    with ZipFile(io.BytesIO(content)) as archive:
        def records(filename):
            with archive.open(name + "/" + filename + ".jsonl") as stream:
                yield from map(json.loads, stream)

        docs = {r["_id"]: tokenize(r["title"] + " " + r["text"]) for r in records("corpus")}
        queries = {r["_id"]: tokenize(r["text"]) for r in records("queries")}
        labels = defaultdict(dict)
        rows = archive.read(name + "/qrels/test.tsv").decode().splitlines()
        for q, d, grade in csv.reader(rows[1:], delimiter="\t"):
            assert d in docs and q in queries and d not in labels[q] and int(grade) > 0
            labels[q][d] = int(grade)
    return docs, {q: queries[q] for q in sorted(labels)}, labels


class Index:
    """BM25 with positive RSJ-style IDF and binary query features."""
    def __init__(self, docs, features, k1=1.2, b=0.75):
        self.ids = sorted(docs)
        self.n = len(docs)
        lengths = np.zeros(self.n)
        posts = defaultdict(list)
        for i, did in enumerate(self.ids):
            counts = Counter(features(docs[did]))
            lengths[i] = counts.total()
            for term, tf in counts.items():
                posts[term].append((i, tf))
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        self.df, self.weights = {}, {}
        for term, pairs in posts.items():
            ix, tf = np.asarray(pairs, dtype=np.int32).T
            df = self.df[term] = len(pairs)
            idf = math.log1p((self.n - df + 0.5) / (df + 0.5))
            self.weights[term] = ix, idf * (k1 + 1) * tf / (tf + norm[ix])

    def search(self, terms):
        scores = np.zeros(self.n)
        for term in sorted(set(terms)):
            if term in self.weights:
                docs, wt = self.weights[term]
                scores[docs] += wt
        rank = np.argsort(-scores, kind="stable")[:100]
        return [self.ids[i] for i in rank if scores[i] > 0]


def fuse(a, b):
    score = defaultdict(float)
    for ranking in (a, b):
        for rank, did in enumerate(ranking, 1):
            score[did] += 1 / (60 + rank)
    return sorted(score, key=lambda d: (-score[d], d))[:100]


def perturb(words, name, qid, kind, seed):
    """Use common token draws for both edits. Pick an occurrence, then a position."""
    if kind == "clean":
        return words, None
    eligible = [i for i, t in enumerate(words)
                if t.isalpha() and len(t) >= 5 and len(set(t)) > 1]
    if not eligible:
        return words, None

    def pick(options, salt):
        key = f"{name}|{qid}|{seed}|{salt}".encode()
        return options[int.from_bytes(hashlib.sha256(key).digest(), "big") % len(options)]

    i = pick(eligible, "token")
    t = words[i]
    if kind == "delete":
        j = pick(range(len(t)), kind)
        edited = t[:j] + t[j + 1:]
    else:
        assert kind == "swap"
        j = pick([k for k in range(len(t) - 1) if t[k] != t[k + 1]], kind)
        edited = t[:j] + t[j + 1] + t[j] + t[j + 2:]
    assert edited != t
    return words[:i] + [edited] + words[i + 1:], i


def neighbors(t):
    for i in range(len(t) + 1):
        a, b = t[:i], t[i:]
        if b:
            yield a + b[1:]
        if len(b) >= 2:
            yield a + b[1] + b[0] + b[2:]
        for letter in string.ascii_lowercase:
            yield a + letter + b
            if b:
                yield a + letter + b[1:]


def make_corrector(df):
    @lru_cache(None)
    def correct(t):
        if t in df or not t.isalpha() or len(t) < 4:
            return t
        return min((c for c in neighbors(t) if c in df),
                   key=lambda c: (-df[c], c), default=t)
    return correct


def evaluate(ranking, grades):
    def dcg(seq):
        return sum(g / math.log2(r + 1) for r, g in enumerate(seq, 1))
    ideal = dcg(sorted(grades.values(), reverse=True)[:10])
    return (dcg(grades.get(did, 0) for did in ranking[:10]) / ideal,
            sum(did in grades for did in ranking[:100]) / len(grades))


def run(name, runs, diagnostics):
    docs, queries, qrels = load(name)
    print(name, len(docs), "documents,", len(queries), "queries", flush=True)
    word = Index(docs, iter)
    char = Index(docs, trigrams)
    correct = make_corrector(word.df)
    for qid, original in queries.items():
        for condition, seed in SCENARIOS:
            q, i = perturb(original, name, qid, condition, seed)
            missing = any(t.isalpha() and len(t) >= 4 and t not in word.df for t in q)
            fixed = list(map(correct, q))
            a = word.search(q)
            b = char.search(trigrams(q))
            both = fuse(a, b)
            ranks = dict(word=a, char=b, rrf=both, gate=both if missing else a,
                         repair=word.search(fixed) if fixed != q else a)
            key = [name, qid, condition, seed]
            for method, ranking in ranks.items():
                ndcg, recall = evaluate(ranking, qrels[qid])
                runs.writerow(key + [method, f"{ndcg:.10f}", f"{recall:.10f}", " ".join(ranking)])
            edit = [original[i], q[i], fixed[i], int(q[i] in word.df),
                    int(fixed[i] == original[i])] if i is not None else [""] * 5
            diagnostics.writerow(key + [len(q), int(missing), int(fixed != q)] + edit)


def main():
    OUT.mkdir(exist_ok=True)
    with gzip.open(OUT / "runs.tsv.gz", "wt", encoding="utf8", newline="") as f, \
            (OUT / "edits.csv").open("w", encoding="utf8", newline="") as g:
        runs, diag = csv.writer(f, delimiter="\t"), csv.writer(g)
        key = ["dataset", "qid", "condition", "seed"]
        runs.writerow(key + ["method", "ndcg10", "recall100", "top100"])
        diag.writerow(key + ["length", "trigger", "changed", "original", "edited",
                             "corrected", "in_vocab", "restored"])
        for name in HASHES:
            run(name, runs, diag)


if __name__ == "__main__":
    main()
