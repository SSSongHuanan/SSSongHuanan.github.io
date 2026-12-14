# When Does Spelling Repair Beat Rank Fusion?

Code and measured results for **A Paired Study of Query Typos in Scientific Search**.

This experiment compares five lexical systems on all 623 BEIR test queries in SciFact and NFCorpus. It tests a single deletion or adjacent transposition, with common token draws across systems. Every score comes from retrieval against the original corpus with fixed relevance judgments.

## Reproduce

Use Python 3.12 with an isolated environment. The reference run used Python 3.12.16, NumPy 2.3.5 and ReportLab 4.4.9. A CPU is sufficient.

```shell
git clone --single-branch --branch aris-typo-retrieval https://github.com/SSSongHuanan/SSSongHuanan.github.io.git aris-typo-retrieval
cd aris-typo-retrieval
python -m pip install -r requirements.txt
python test_experiment.py
python experiment.py
python analyze.py
python verify.py
python diagnostics.py
python figures.py
```

The first experiment run downloads the two public archives from the [BEIR data host](https://github.com/beir-cellar/beir#beers-available-datasets) and verifies their SHA-256 hashes. For offline use, put the original [SciFact](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) and [NFCorpus](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip) zip files in `data/`. The original datasets remain subject to their respective terms. No model weights, API keys or training are needed.

## Main result

Mean nDCG@10 across each query's ten attempted edits, five per error type.

| Collection | Word | Trigram | RRF | Gated RRF | Repair | Repair minus RRF, 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SciFact | 0.6344 | 0.6538 | 0.6644 | 0.6644 | 0.6613 | -0.0031 [-0.0210, +0.0154] |
| NFCorpus | 0.1569 | 0.2485 | 0.2446 | 0.2431 | 0.3000 | +0.0555 [+0.0396, +0.0719] |

RRF scores highest on the original queries in both collections. Repair ranks relevant documents higher on average on noisy NFCorpus, while RRF retains higher pooled Recall@100. The same early-ranking advantage for repair is unresolved on SciFact. Results concern specific synthetic edits.

## Protocol

* Word and boundary-padded character trigram indexes use BM25, binary query feature weights, k1 = 1.2 and b = 0.75. Each list contains at most 100 positive-scoring documents. Document ties use ascending string IDs.
* Reciprocal rank fusion (RRF) sums 1/(60 + rank) across available lists. Gated RRF falls back to the word list unless an alphabetic token of length at least four is absent from the word index.
* Repair replaces each such absent token by the highest document-frequency vocabulary entry at one character edit, with alphabetic tie-breaking. A missing candidate leaves the token unchanged.
* Seeds 11, 23, 37, 53 and 71 select an alphabetic token of at least five letters with at least one unequal adjacent pair. Both edit types use the same occurrence. All 300 SciFact queries and 300 of 323 NFCorpus queries qualify. The other 23 stay in the evaluation unchanged.
* nDCG@10 uses linear relevance gains. Recall@100 treats all positive judgments as relevant. The independent standard-library verifier reconstructs both metrics from every ranked list and checks all 30 summary rows to 1e-8.
* The bootstrap resamples original query IDs, after averaging the seed draws within each query. It uses 10,000 paired samples with NumPy seed 2026. Mixture curves interpolate between original and attempted-edit conditions, retaining paired resamples at each point.

## Files

| Path | Contents |
| --- | --- |
| [summary.csv](results/summary.csv) | All 30 mean scores for both metrics, with sample SD across seeds where applicable |
| [seeds.csv](results/seeds.csv) | 110 per-seed system evaluations including original queries |
| [paired.csv](results/paired.csv) | 56 paired contrasts, percentile intervals and win/tie/loss counts |
| [diagnostics.csv](results/diagnostics.csv) | Eligibility, trigger counts, exact token restoration, empty results and subgroups |
| [SciFact](results/scifact_mixture.csv) and [NFCorpus](results/nfcorpus_mixture.csv) | 101 mixture values and pointwise intervals per collection |
| [refine-logs](refine-logs/) | Experiment plan, evidence report and paper outline |

Running the scripts also writes `results/runs.tsv.gz` (34,265 top-100 lists), `results/edits.csv` (6,853 query inputs) and `assets/` (vector plots and LaTeX tables). The repository distributes the aggregate CSVs. Re-running generates the detailed traces locally. Repeated runs overwrite generated files.

## Research workflow

[ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/676f77f0b4bb0d6e76a9188517f550d60fe4b1e6/skills/skills-codex) provided the Markdown skills used in Codex for experiment planning, analysis, paper planning, writing and compilation checks. A separate Codex agent wrote the independent evaluator. No external cross-model review is claimed. See [Yang, Li and Li (2026)](https://arxiv.org/abs/2605.03042) for the workflow and [Thakur et al. (2021)](https://arxiv.org/abs/2104.08663) for BEIR.
