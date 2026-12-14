# Experiment plan

ARIS /experiment-plan, 2026-12-14. The research question is whether detecting a missing dictionary entry is enough to decide how to recover from one query typo in scientific search.

## Claims to test
1. Compare word retrieval with unconditional and vocabulary-triggered word/character fusion under an identical edit. A meaningful recovery needs a positive paired nDCG@10 difference on noisy queries. Evaluate the clean difference separately. Look for failures on either collection.
2. Check whether direct spelling repair offers a simpler alternative, especially when the missing term has a strongly preferred correction. A fusion win over word-only retrieval alone would not establish an advantage over correction.

## Required blocks
* Use the BEIR test judgments for SciFact and NFCorpus, all queries and all documents, with title and text. No parameter fitting or access to labels for search. Evaluate original, deletion, and unequal adjacent letter swap. Use seeds 11, 23, 37, 53 and 71 for each noise type. Pick one eligible alphabetical token of at least five letters and retain ineligible queries unchanged.
* Compare word BM25, padded trigram BM25, reciprocal rank fusion of the top 100 (constant 60), conditional fusion if any alphabetic token of at least four letters is out of vocabulary, and word BM25 after correcting each such token to its most frequent single-edit neighbor by document frequency. Use k1=1.2, b=0.75 for both indexes. Resolve ties deterministically.
* Report mean linear-gain nDCG@10 and positive-label Recall@100 with per-seed variability. Pair nDCG differences by original query after averaging the draws, then resample query IDs with replacement for 10,000 replicates. Report percentile intervals. This is an exploratory diagnostic, without a claim of universal superiority.
* Check how often the gate fires on untouched queries, whether edited spellings already exist, and how often correction reverses the edit. Inspect examples including a failure. Measure whether the preferred system changes with the share of edited queries if clean and noisy rankings disagree.

## Milestones and risks
| Stage | Decision | Cost estimate |
| --- | --- | --- |
| Sanity | Verify archive identities, edits, toy ranking and metrics before running | seconds |
| Retrieval | Run all five systems on the same input strings | CPU only, minutes |
| Validation | Recompute scores from saved ranked IDs, audit split coverage and ties | seconds |
| Analysis | Report null or negative contrasts and label limitations | minutes |

Do not extrapolate these two edits to natural traffic. The vocabulary is index-specific. A large share of real-word errors would weaken the trigger. Repeated perturbations of one query are dependent. No new neural architecture or cross-domain SOTA claim is planned.
