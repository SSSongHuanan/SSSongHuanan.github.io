# Results and claim boundaries

ARIS /analyze-results. Read the summary and paired files in results/. Scores use a 0 to 1 scale. Pooled noise averages five draws of each operation within each original query.

| Collection | Word | Trigram | RRF | Gated RRF | Repair |
| --- | ---: | ---: | ---: | ---: | ---: |
| SciFact | .6344 | .6538 | .6644 | .6644 | .6613 |
| NFCorpus | .1569 | .2485 | .2446 | .2431 | .3000 |

* Both RRF and repair improve over word BM25 in the pooled comparison on both collections. Repair minus RRF on SciFact is -0.0031 (95% paired query interval -0.0210 to +0.0154). On NFCorpus it is +0.0555 (+0.0396 to +0.0719).
* A vocabulary trigger routes 2,930/3,000 SciFact and 2,977/3,230 NFCorpus attempted edits to RRF. It also fires for 58/300 and 52/323 original queries. It misses the benefit of fusing many well-formed queries.
* Only 300/323 NFCorpus topics have an eligible token. Among those, the repair advantage is +0.0606. On NFCorpus, repair wins on early ranking and loses on mean pooled recall against RRF. See diagnostics.csv and summary.csv.
* The exploratory NFCorpus mixture crosses at 13.6% assigned to a synthetic edit. Endpoints are paired and the original-query interval spans zero. This is a sensitivity calculation under a fixed query distribution.
* The correction model is unusually well matched to single-edit noise. A mixed or natural error stream may change the ordering. No neural model or application latency comparison was run.
