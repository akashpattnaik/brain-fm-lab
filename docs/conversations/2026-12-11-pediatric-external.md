# 2026-12-11: Pediatric external test

**Done:** streaming code (reproduces HUP spikes, regions, band power and embeddings exactly on 14 recordings), 159 of 159 subjects processed, scored once.

**Decisions:** cap each recording at its first 10 minutes; drop windows with blank signal (both amendments to ADR 0016, before scoring).

**Result:** model beats the spatial null; spike rate beats the model. [Details](../experiments/2026-12-11-pediatric-external.md).

**Open:** why spike rate is so much stronger here than on HUP; pediatric derived features are not yet versioned in DVC.

**Next:** figures, then the LinkedIn post.
