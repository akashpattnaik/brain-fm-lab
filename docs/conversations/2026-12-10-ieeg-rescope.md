# 2026-12-10: Rescope to iEEG seizure localization
**Decisions:** plan v3 (ADR 0007), protocol (0008), spike detector rule (0009), DVC accepted (0006). Non-commercial research; HUP onset zone first; band-power and untrained-model controls; open data only.
**Review of earlier work:** packages empty, no run entry point, splits, W&B or DVC yet; import-linter not configured.
**Done:** dataset and license evaluation; cards for the model, three datasets and two detectors.
**Open questions:** see [../roadmap.md](../roadmap.md).
**Spike detectors (same day):** Janca imported, AiED ported; Janca chosen (ADR 0009). AiED port does not exactly reproduce its sample output.
**Amendment:** selection is now by per-patient rank correlation; Janca threshold frozen at 4.5. Janca and AiED are not distinguishable on it.
**Workflow:** one PR at a time, then stop for review.
**Feasibility (same day):** UBM runs on MPS at 0.10 s per window; positions and contact order checked. Replaced `neuralbench==0.4.0` with `universal-brain`; library upgrades left detector scores identical.
**Correction:** the paper does not name HUP; overlap of the public checkpoint with HUP is unknown, not established.
**Data layer (same day):** layout in ADR 0010 (BIDS, Parquet, safetensors); one detector (Janca) for this phase; HUP tables and split manifest built, 56 eligible patients; DVC local cache only.
**Pooling:** two secondary checks added to ADR 0008 (first 5 minutes; mean plus standard deviation).
**Next:** baselines, on the user's go-ahead.

**Baselines (same day):** choices fixed in ADR 0011 first. Region plus density 0.76, position 0.70, spikes 0.74, band power 0.72 (AUROC, 56 patients).
**Decided:** the model must also beat region plus density (ADR 0008 amendment, after baseline scores, before model scores).
**Next:** model run, on the user's go-ahead.
**After code review:** nine findings fixed (data checks, equal time windows, three seeds, penalized Conrad baseline the model must also beat). Conclusions unchanged; position alone 0.69.
**Cross-validation:** switched to 5-fold by patient, 3 repeats (after baseline scores, before model scores). A PCA check was proposed and declined.
**Model step, part 1:** ADR 0012 (proposed) fixes embeddings, controls and tests. All HUP recordings embedded (trained model and five controls, 4.1 GB). Timed on scrambled labels only; no model score yet.

**Core result (same day):** model 0.81 against 0.68 (position) and 0.76 (region plus density); passes both required tests. Combined models are in effect the model alone (shared penalty swamps the small blocks). Gain over the published null is in SEEG only.
**Next:** exploratory balanced re-analysis (undecided), bipolar check, then step 7.

**Head to head (exploratory, ADR 0013):** model 0.81; spikes 0.74; region plus density 0.76; band power 0.72; all conventional combined 0.83. The model beats each alone, not the combination. Stacking deferred.

**Better readout (ADR 0014, proposed):** attention over time windows on the frozen model, with the same small network for the conventional features. Built and timed on scrambled labels; not yet run. Contact order does not change embeddings (checked).

**Figures and surgery tests:** group plots and 3D brain maps added. Channel test: model 0.825, clearly above spikes and spikes plus band power, level with the combined baseline. Outcome test: nothing predicts seizure freedom, clinicians' onset zone included. On brain signal alone (positions blanked) the model matches spikes plus band power (script not committed). Resection labels look incomplete.

**External test planning:** ADR 0016 drafted for pediatric ds005398 (100 subjects for the channel test, 159 for outcome; all grid electrodes). The pediatric set and the HUP onset-zone task are both inside NeuralBench through Omni-iEEG. DRE-LZSH channel numbers appear to index each file's channel list (inferred from its tables), and its onset zone covers about 40% of contacts. OSF registration deferred.
