# Paper plan

ARIS /paper-plan. Empirical diagnostic, CVPR 2026 layout. The question is when a single spelling repair is more useful than rank fusion.

| Evidence | Claim boundary | Placement |
| --- | --- | --- |
| All original and edited means, sample variation across five seeds | Separate loss from absolute effectiveness | Introduction and main table |
| Paired differences per original query | No clear noisy winner between repair and RRF on SciFact | Results |
| Routing counts and empty lists by length | Descriptive association with short queries, no causal attribution across collections | Analysis |
| Three NFCorpus deletion examples | A unique neighbor, a misleading frequency prior and a vocabulary collision | Failure analysis |
| Linear mixture with paired uncertainty | Illustrative assignment shares only | Discussion |
| Per-seed metrics and all test query counts | Auditable replication | Appendix |

Keep unchanged topics in the main experiment and report the eligible-only sensitivity separately. Identify what ARIS and Codex did, and link the public implementation. Avoid any claim of a new algorithm, benchmark leadership or a real-world error rate.
