# 0014: A better readout of the frozen model
Status: accepted (2026-12-10, user merged PR 15), **exploratory** (HUP scores have been seen); written before any readout score

**Context:** The linear probe averages a contact's windows and fits logistic regression (AUROC 0.810). A readout that weights time windows and learns features might do better. The model stays frozen.
**Options:** this; LoRA fine-tuning (needs a GPU, later if this looks promising).
**Decision**
- **`model_attention`:** each window's 768 numbers go through one hidden layer (tanh); a learned weight per window (softmax) averages them; one linear output. Inputs are standardized within patient by the mean and spread of the time-averaged embedding, as for the linear probe.
- **`model_mlp`:** the same without attention, on the time-averaged embedding. Separates "non-linear" from "chooses windows".
- **`conventional_mlp`:** the same network on the 11 conventional inputs, so the baseline gets the same chance.
- Same folds and seeds. Settings chosen on the inner folds by mean per-patient AUROC: hidden size 8 or 32, weight decay 0.01, 0.1 or 1. Fixed: AdamW, learning rate 0.001, 30 epochs, one patient per step, loss weighted by contact count.
- Runs on the CPU (faster than the GPU for fits this small). Estimated from scrambled-label timing: about 20 minutes in all.
- All recordings only. Comparisons, in order: attention minus linear probe; attention minus `conventional` and `conventional_mlp`; the rest are for interpretation.
- Contact order does not matter: the readout treats each contact alone, and reordering the model's input channels changed no embedding (3 recordings). Window order does not matter either (no time position).

**Consequences:** A gain on HUP is optimistic and needs the untouched pediatric data to confirm.
