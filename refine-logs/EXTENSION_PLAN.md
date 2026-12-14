# Follow-up analyses

ARIS experiment planning addendum. The main experiment is already known. These choices are exploratory and were fixed before running the new contrasts.

* Partition the observed gap by empty versus nonempty Word results before and after editing. Separate in-vocabulary collisions, unavailable repairs, restoration and wrong corrections. Both partitions can use the original query only for analysis.
* Vary only the reciprocal rank offset over 0, 10, 60 and 100. Reuse the two original positive-score top-100 lists. The original offset 60 must reconstruct every saved RRF list. Keep the document tie rule fixed.
* Test whether the observed query can guide the choice between repair and RRF. Use Repair if a word would change, or use a stricter policy requiring exactly one missing eligible occurrence with exactly one candidate. Otherwise use RRF. Neither policy sees the original, the edit metadata or judgments.
* Use the original test inputs, both metrics and the same paired query bootstrap. Keep all configurations in the record. Interpret any apparent gains as hypotheses for new test data.
