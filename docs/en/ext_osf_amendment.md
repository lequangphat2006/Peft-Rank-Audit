# OSF registration update text (paste into the Amendment / Update section)

**Title:** Amendment 2026-10-26 — EXT-1 extension (PhoBERT + LoRA, 5 ranks × 16 seeds)

Following advice from the supervisor and before running any new experiment, we pre-register an extension: (1) PhoBERT + LoRA at ranks {1, 4, 8, 16, 32}, 16 seeds (300–315), 6 epochs; (2) the same LR-selection procedure as XLM-R (grid {1e-4, 2e-4, 5e-4, 1e-3} plus a single-step extension, tuning seeds 400–402, ties within 0.005 resolved to the smaller LR); (3) a new confirmatory family E1–E3 (Holm, m = 3): E1 model × rank interaction on Macro-F1; E2 TOST (δ = 0.01) for PhoBERT; E3 NLL increases with rank for PhoBERT; (4) robustness branches (fixed LR 2e-4, second-best LR, fixed α = 16) and a pre-specified conclusion rule. We disclose that earlier PhoBERT B1/V4 results were seen before this registration; EXT-1 is a replication-and-extension on fresh runs. Details: docs/analysis_plan_v2.1_extension.md (git tag analysis-plan-v2.1). Plan v2.0 is unchanged.

**OSF Registration URL:** https://osf.io/a2mn5/
