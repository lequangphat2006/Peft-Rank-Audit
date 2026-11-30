# Analysis plan amendment v2.1 — EXT-1 extension (PhoBERT + LoRA)

**Date written:** 2026-10-26 (before any EXT-1 run was made).
**Source of the proposal:** the supervising instructor (asked for added PhoBERT + LoRA experiments to align with the main XLM-R + LoRA design).
**Relation to v2.0:** `docs/analysis_plan_v2.0.md` (tag `analysis-plan-v2.0`) is **not edited**. This document is a dated supplement; one reference line was added to section 9 of v2.0.

## 0. Summary
Added for PhoBERT + LoRA: all 5 ranks {1, 4, 8, 16, 32}, 16 seeds per rank, keeping 6 epochs, and using **exactly the XLM-R LR selection and evaluation procedure**. Goal: increase reliability and create a consistent basis for comparing the effect of rank across the two models. On that basis, this plan registers **a single confirmatory question about the two-model comparison (E1, the model × rank interaction)**, two questions repeating H1/H2 for PhoBERT (E2, E3), robustness branches, and a decision rule.

## 1. The instructor's three requests and how they are met
| Request | How EXT-1 does it | Script / file |
|---|---|---|
| Add rank 8 so that {1, 4, 8, 16, 32} is complete | Build an LR map v2 with all 5 ranks; preflight is mandatory (the old LR map lacks rank 8, which made `run_pilot.py` skip that rank **without reporting an error**) | `ext_lr_rule.py`, `ext_preflight.py` |
| 16 seeds per rank, keep 6 epochs | Seeds 300–315 (300–307 are the seed numbers used in the old B1; 308–315 are new), cell **B1X** (everything re-run so it has the same commit, same library versions, and full logits and ΔW) | `scripts/run_ext_phobert.sh final`, `ext_merge.py` |
| Same LR selection and evaluation procedure as XLM-R | Grid {1e-4, 2e-4, 5e-4, 1e-3}, 3 tuning seeds **400–402** (separate from the main-run seeds), scored on calibration, ties within 0.005 choose the smaller LR, extend exactly one step beyond the edge (5e-5 / 2e-3), crashed runs with F1 < 0.25 are kept and reported | `ext_lr_rule.py` (verified to reproduce 5/5 of the registered XLM-R LRs) |

## 2. Reasons for the changes relative to the old B1/V4
1. The old PhoBERT LR map lacks rank 8; the grid has only 3 LRs {1e-4, 2e-4, 5e-4}, with no 1e-3 and no application of the edge-extension rule; rank 32 chose 1e-4 (the lower edge of the grid).
2. The old tuning seeds (300–302) coincide with the first 3 main-run seeds (300–307); XLM-R uses separate tuning seeds 400–402.
3. 8 seeds give wider confidence intervals than needed for comparing two models.

## 3. Design
| Component | Value |
|---|---|
| Model | `vinai/phobert-base` (word-segmented text) versus `FacebookAI/xlm-roberta-base` (R1 results already exist, **not re-run**) |
| Data | UIT-VSFC sentiment, same train / calibration / test split (1,599 test samples); the PhoBERT version differs only in the word-segmented `text` column, and test labels must match line by line (checked by preflight) |
| Rank | 1, 4, 8, 16, 32; α = 2r; target modules as in R1 |
| Training | 6 epochs, batch 32, max_len 128, fp16, same `run_pilot.py` |
| Main-run seeds | 300–315 (16) |
| Seed tune LR | 400–402 (3) |
| LR scoring | Macro-F1 on calibration, test is not used |
| Cell | TUNE_PHO (tuning), B1X (main run and the PhoBERT robustness branches) |

## 4. EXT confirmatory family (Holm, m = 3, α = 0.05)
Estimate for each seed: the OLS slope of Macro-F1 on log2(rank) over the 5 ranks, multiplied by the log2 span (= 5) → "total rank 1→32 effect", the same estimand as H1. With a balanced design, the mean over seeds equals exactly the OLS estimate with seed fixed effects from `analyze_global.py`.

| Code | Statement | Test |
|---|---|---|
| **E1 (primary)** | PhoBERT's total rank effect differs from XLM-R's (model × rank interaction) | Two-sided Welch on the per-seed total effects (16 vs 16); cross-checked by a permutation test and a mixed model (random effect for seed) |
| E2 | PhoBERT's total rank effect is equivalent within δ = 0.01 | TOST, 90% CI (repeats H1 for PhoBERT) |
| E3 | PhoBERT's NLL increases with rank | One-sided, NLL slope > 0 (repeats H2 for PhoBERT) |

None of the E1–E3 results is "expected" as a condition for reporting: every result is reported.

## 5. Secondary analyses (reported with CIs, not asserted by p-values)
- TOST with δ = 0.02 (sensitivity); direct TOST on the mean difference rank 32 − rank 1 (90% CI).
- Test of nonlinearity (linear log2(rank) versus categorical rank) and "rank saturation" (the smallest rank within 0.005 of the largest F1; descriptive).
- Neutral-class Macro-F1; crash rate by (rank, LR).
- NLL and ECE after temperature scaling (T estimated on calibration), comparing the two models (`ext_calibration.py`).
- Effective rank, stable rank, and Frobenius norm of ΔW by rank and model (`ext_deltaw.py`).
- Sensitivity to the number of seeds: first 8 seeds, new 8 seeds (308–315), 16 seeds.
- α sensitivity (α = 2r versus fixed α = 16; `ext_alpha.py`).

## 6. Robustness branches and decision rule (recorded in advance)
Robustness branches (both models, same 5 ranks, 8 seeds): (a) **fixed LR 2e-4**; (b) the **second-best LR** from each model's tuning table; (c) the old V4 LR map (PhoBERT only, ranks present in the old map), only to compare with the old results.

**Decision rule.** One may write "the effect of rank depends on the model" only when all of the following hold:
1. p_holm(E1) < 0.05;
2. the 95% two-level bootstrap CI of the interaction effect (resampling both the test set and the seeds, with the same test-sample indices for both models) does not contain 0;
3. the sign of the interaction effect is the same in branches (a) and (b).

If these are not met, the conclusion is "insufficient evidence" and is written as such. Even if they are met, the paper does **not** attribute it to architecture: the two models differ simultaneously in tokenizer, word segmentation, vocabulary, pre-training data and parameter count (see `docs/ext_design_parity.md`).

## 7. LR rule (unchanged from v2.0 section 5 and the 2026-10-17 line of section 9)
A single extension step; no further extension. If the chosen LR still lies on the edge after extension, record it in the limitations. Crashed runs stay in the means used to choose the LR. This rule was validated by running `ext_lr_rule.py` on the XLM-R tuning table: it reproduces the registered LR for all 5 ranks.

## 8. Sample size and stopping rule
Fixed sample size (16 seeds). No early stopping based on results; no seeds added after seeing results. Report both 8-seed and 16-seed results.

## 9. Crashed runs, exclusions and reporting
Crashed runs (Macro-F1 < 0.25) stay in the analysis and are reported by (rank, LR). No run is excluded because of its result. All runs use the same commit and library versions as R1 (peft 0.21.2, transformers 5.16.1) and the same fp16 precision; the GPU type is recorded.

## 10. Disclosure of the data status (important for confirmatory validity)
- Before writing this document, the author **had seen** the old PhoBERT B1/V4 results (4 ranks, 8 seeds) and knew the direction of the effect (PhoBERT increases with rank, XLM-R is flat). Therefore E1 is a **pre-registered replication and extension test on new data**, not an independent discovery.
- New data: all B1X runs are re-run (new cell); the 8 seeds 308–315 have never appeared before. The first three old tuning seeds are no longer used (replaced by 400–402).
- Seeds 300–307 reuse the old seed numbers but are new runs (which may not be identical because of GPU nondeterminism). The results of the 8 new seeds 308–315 alone are reported as a sensitivity analysis.
- The preview results on old data (`results/ext/preview/`) are only for testing the analysis pipeline and are **not** used as confirmatory evidence.

## 11. What is not claimed
No claim about architectural causes; no claim about results for tasks other than UIT-VSFC sentiment; H3 (rank × epoch) is tested only for XLM-R because PhoBERT is only run for 6 epochs (optional level P3: run 3 epochs if time permits).
