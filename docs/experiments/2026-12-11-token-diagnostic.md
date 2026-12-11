# 2026-12-11: What the model's 0.5 s tokens carry (diagnostic, HUP)
**Setup:** [ADR 0017](../decisions/0017-token-pooling.md) amendment; the reading rule was committed before running. `uv run python scripts/diagnose_tokens.py experiment=headtohead`. Tables: [summary](../benchmarks/token-diagnostic.csv), [per subject](../benchmarks/token-diagnostic-per-subject.csv).

| Question | Result | Rule says |
|---|---|---|
| Do tokens show detected spikes? Within a contact, spike tokens against the rest, classifier from other subjects | AUROC 0.990 (95% CI 0.987 to 0.993), 55 subjects, 1605 contacts | yes (0.75 or higher) |
| Does spike rate add to the model's score? | +0.013 AUROC (-0.004 to 0.035), average precision +0.016 (-0.017 to 0.050) | no |

**Reading:** the tokens carry what the detector finds, and adding spike rate did not clearly help. By the rule, token pooling is set aside in favour of earlier layers or more training subjects.

**Limits:** this does not test pooling itself. A gain of up to about 0.035 from spike rate is not ruled out. The detector is not ground truth, and signal size alone might separate spike tokens. HUP only; on pediatric data spike rate beat the model.

**Correction:** a first run gave 0.60. It read the cached tokens with contacts and time steps in the wrong order; the order was confirmed by perturbing one half-second of one contact, fixed with a test, and that run discarded.
