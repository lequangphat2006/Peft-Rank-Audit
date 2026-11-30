# Preview — NOT confirmatory results

The files here were produced by running the `code/ext_*.py` scripts on the **existing old data** (PhoBERT B1/V4: 4 ranks × 8 seeds, old LR map; XLM-R R1: 16 seeds) in order to (1) test the analysis pipeline and (2) show the effect size that can be expected. Do not use them as confirmatory evidence (see `docs/analysis_plan_v2.1_extension.md` section 10).

| File | Contents |
|---|---|
| `preview_confirmatory_legacy.txt/.json` | E1–E3 on the old data (4 ranks, no bootstrap because the repo does not contain PhoBERT logits) |
| `preview_analysis_phobert_legacy.txt/.json` | Table by rank, TOST, nonlinearity, seed sensitivity for the old PhoBERT |
| `preview_calibration_xlmr.txt/.json` | Temperature scaling + ECE for XLM-R R1 (possible because logits exist) |
| `selfcheck_bootstrap_xlmr_split.txt` | Two-level bootstrap check on real logits: split the 16 XLM-R seeds into two halves → expected Delta ≈ 0 and the CI contains 0 |
| `validate_lr_rule_on_xlmr.txt` | `ext_lr_rule.py` reproduces exactly 5/5 of the registered XLM-R LRs from the original tuning table |
| `fig13/14/15_*.png/pdf` | Sample figures (4 ranks, old data) |
