# Design decisions

> Updated 2026-10-15: the topic has changed direction to global rank (see `docs/pivot_v2.md`). The Pilot, Gate G1, and Stage 1 sections below are **history of the old direction**; the current direction is at the end of the file and in `docs/analysis_plan.md`.

> Updated 2026-10-16: **Dr. Huyên has delegated all decisions to the lead author.** The tag `analysis-plan-v2.0` will be applied by the author without waiting for approval. The sections below are history.

## OSF Pre-registration (2026-10-16)

| Item | Value |
|---|---|
| URL | https://osf.io/a2mn5/ |
| **DOI** | **10.17605/OSF.IO/A2MN5** |
| Short ID | a2mn5 |
| Title | Global LoRA Rank On XLM-R/UIT-VSFC: Confirmatory Analysis Plan V2.0 |
| Status | **Public** |
| Submission date | 2026-10-16 |
| Public date | 2026-10-16 |
| Related git tag | analysis-plan-v2.0 (commit 9ce42ae) |
| Original project | https://osf.io/r87m3 |

This registration locks analysis plan v2.0 before any confirmatory run (H1-H3, seeds 200-215). Any later changes are recorded in `docs/analysis_plan_v2.0.md` section 9, and the registration is updated if needed.

## Full decision authority (2026-10-16)

| Item | Value |
|---|---|
| Level L or C | **L** (Core) |
| Tag `analysis-plan-v2.0` | Applied by the author |
| Project title | Keep per `docs/pivot_v2.md` section 6 |
| Author order | Unchanged: Dr. Huyên corresponding, Phát co-author |
| Internal deadline | Submit 12-14/12/2026 per v4.1 |
| Journal | To be decided after R1 results (expected 11-06) |

## Reference baselines (2026-10-16)

| Configuration | LR | n | Test F1 | Cal F1 | Test NLL |
|---|---|---|---|---|---|
| Head-only (floor) | 2e-4 | 8 | 0.5879 ± 0.0043 | 0.5825 | 0.4228 |
| **Full FT (ceiling)** | **2e-5** | 5 | **0.8486 ± 0.0084** | 0.8165 | 0.2782 |
| Full FT (LR sai → collapse) | 2e-4 | 5 | 0.2199 ± 0.0000 | — | — |

**Note:** LR 2e-4 (used for LoRA rank 8) makes full FT collapse. Full FT needs LR = 2e-5.

**Side finding:** LoRA rank 32 (smoke test v2, 1 seed, 3 epochs) reaches Test F1 = 0.8442, NLL = 0.2064 — close to full FT in discrimination, better in calibration. To be confirmed in Phase 1a.

## Seed reference

| Seed range | Used for |
|---|---|
| 100–114 | Pilot, Stage 1a–1c (exploratory) |
| 200–215 | R1 (main) |
| 300–307 | Cell B |
| 400–402 | Tune |
| 500–502 | Trial of σ per B cell |
| 600–607 | Reference (head + full FT) |

## Environment


| Item | Value |
|---|---|
| Local GPU | RTX 3050 4GB, torch CPU-only |
| Train GPU | Kaggle T4 16GB |
| Local role | Code, prepare, analyze |
| Kaggle role | Train |
| Seed reference (head/full FT) | 600–607 (8) |

## Model

| Item | Value |
|---|---|
| Base model | FacebookAI/xlm-roberta-base |
| Num labels | 3 |
| Max length | 128 |

## Data

| Item | Value |
|---|---|
| Dataset | UIT-VSFC sentiment |
| Split | 12780 / 1598 / 1599 |
| Class dist train | neg 5986 / neu 522 / pos 6272 |
| Loss | Unweighted cross-entropy (`--class_weight none`); old docs saying "class-weighted" were wrong relative to the code |
| Resampling | None |

## Training

| Parameter | Value |
|---|---|
| Batch size | 32 (T4) |
| Epochs | 6 |
| LR | 2e-4 |
| Warmup | 10% |
| Weight decay | 0.01 |
| Clip grad | 1.0 |
| Precision | bf16 |

## LoRA

| Item | Value |
|---|---|
| Base rank | 8 |
| Alpha | 2r |
| Target modules | 6 per layer |
| Total modules | 72 |

## Pilot

| Item | Value |
|---|---|
| Cell | C1 |
| Seeds | 100–104 |
| Ranks | 1, 32 |
| Total runs | 125 |

## Gate G1

| Criterion | Threshold / Action |
|---|---|
| rho ≥ 0.5 | Run the main experiment |
| 0.2 ≤ rho < 0.5 | Narrow the scope |
| rho < 0.2 | Switch to coarse units |
| Permutation p | < 0.05 |

## Eval protocol (2026-10-05)

- **Calibration split** is used to choose the LR (LR grid, 1 seed).
- **All methods** are evaluated on the calibration split for a fair comparison (applies to the pilot and Stage 1a–1c).
- **Test split** stays untouched, used only for the final report after hyperparameters are locked.
- **For the H1–H3 confirmatory family (global sweep, 2026-10-15):** the primary metric is test (LR locked by calibration, nothing selected by test); calibration is only used to fit the temperature. See `analysis_plan.md` sections 2–3.
- **Absolute F1** on calibration may be optimistic by ~0.005–0.01 relative to test.
- **Logits** are saved to `results/pilot/logits/` for Paper B (calibration).

## Pre-registered test family (Stage 1)

- **H1a:** `attention.self.key`, seeds 105–109, paired within-seed delta.
- **H1b:** `intermediate.dense`, seeds 105–109, paired within-seed delta.
- **Holm m=2** for the confirmatory tests.
- Seeds 100–104 are used only to **generate hypotheses**, not to test them.

## Stage 1 plan

| Step | Config | Time |
|---|---|---|
| 1a | Dose-response: key + inter.dense × rank {1, 4, 16, 32} × seed 100, 105 | ~2.3 hours |
| 1b | 6-epoch test: 2 mod × rank {1, 32} × seed 100, 105 × 6 epochs | ~1.5 hours |
| 1c | Module-type: 6 mod × 2 rank × seeds 105–109 | ~7 hours |
| 1d | Layer-group intervention: 3 group × 2 rank × seeds 100–109 | ~7 hours — **not run, replaced by the global sweep** |

## Stage 1 decision rule

| τ² lower CI | Decision |
|---|---|
| ≥ 0.004 | Run Stage 2 (add 10 seeds) |
| 0.002–0.004 | Write an "insufficient evidence" paper |
| < 0.002 | Negative result, equivalence test δ=0.01 |

## Stage 1 results (2026-10-15)

- 1a: `intermediate.dense` ρ = 0.878 (2 seeds); 1b: the rank 1 vs 32 gap shrinks ~6× at 6 epochs (suspected underfitting).
- 1c (6 modules × 4 ranks × seeds 105–109, 6 epochs): no module is significant (Holm = 1.0); F-test of slope heterogeneity across modules: F1 p = 0.83, NLL p = 0.35; ρ of `intermediate.dense` = 0.008.
- Decision: the "negative result" branch of the table above; Stage 1d and Stage 2 are not run; switch to the global sweep.

## Current direction (2026-10-15)

| Item | Value |
|---|---|
| Question | What does global rank do to Macro-F1 and NLL; does it depend on the training budget? |
| Main cell | R1: UIT-VSFC sentiment, XLM-R-base |
| Rank | {1, 4, 16, 32} global, α = 2r |
| Budget | 3 and 6 epochs |
| Confirmatory seeds | 200–215 (16); R2 replication: 300–307 (8) |
| Confirmatory family | H1 (TOST δ = 0.01 on F1), H2 (NLL increases), H3 (rank × epoch interaction); Holm m = 3 |
| Primary metrics | Unweighted Macro-F1 and NLL on test |
| Precision | bf16 (still open: the T4 has no native bf16) |

## Phase 1 baseline (2026-10-16, after the benchmark)

| Item | Value |
|---|---|
| Rank set | {1, 4, 8, 16, 32}, global |
| LR | Tuned per rank on calibration (grid {1e-4, 2e-4, 5e-4, 1e-3}, seeds 400-402) |
| Budget | 3 and 6 epochs (Phase 1a); 10, 20%, 50% (Phase 3) |
| **Precision** | **fp16** — benchmark 2026-10-16: bf16 21.9s vs fp16 6.7s (3.27×) on T4 SM 7.5 |
| Method | lora (default), full (ceiling), head (floor) |
| Alpha mode | 2r (default), fixed:16, rslora (sensitivity, level C) |
| Seed R1 | 200-215 |
| Seed tuning | 400-402 |
| Seeds for σ trial | 500-502 |
| Cell R1 | UIT-VSFC sentiment × XLM-R-base |
| Cell B1 | VSFC × ViSoBERT/PhoBERT |
| Cell B2 | VSMEC × XLM-R-base (fallback: `SetFit/ag_news` if there is not enough time) |
| Cell B4 | AG News × XLM-R-base |
| Shard | split by seed: `--shard 0/2` → even seeds, `--shard 1/2` → odd seeds |

## Reference baselines (2026-10-16)

| Configuration | LR | n | Test F1 | Cal F1 | Test NLL |
|---|---|---|---|---|---|
| Head-only (floor) | 2e-4 | 8 | 0.5879 ± 0.0043 | 0.5825 | 0.4228 |
| **Full FT (ceiling)** | **2e-5** | 5 | **0.8486 ± 0.0084** | 0.8165 | 0.2782 |
| Full FT (LR sai → collapse) | 2e-4 | 5 | 0.2199 ± 0.0000 | — | — |

**Important note:** LR 2e-4 (used for LoRA rank 8) makes full FT collapse to the majority class (F1 = 0.22). Full FT needs LR = 2e-5. This is evidence that the LR must be tuned separately for each PEFT method — consistent with the lit review (Biderman 2024, LR Matters 2026).

**Side finding:** LoRA rank 32 (smoke test v2, 1 seed, 3 epochs) reaches Test F1 = 0.8442, NLL = 0.2064 — close to full FT in discrimination and better in calibration (0.2064 vs 0.2782). To be confirmed in Phase 1a.

## Near-duplicate QC (2026-10-16)

Method: TF-IDF `char_wb` (3-5 gram), cosine similarity with train. Thresholds 0.90, 0.95, 0.98.

| Split | ≥0.90 | ≥0.95 | ≥0.98 | max_sim_mean |
|---|---|---|---|---|
| Calibration | 12.20% | 5.19% | 0.69% | 0.652 |
| Test | 10.44% | 3.81% | 0.56% | 0.649 |

**Note:** The old CHANGELOG note (test ~2.6% at threshold 0.95) used word-level TF-IDF; the new method uses char_wb n-grams so it catches more pairs. Both are valid, differing in the definition of "near-duplicate". Not enough to change the conclusion — the leak affects all 5 ranks equally.

Script: `code/check_near_dup.py`. Raw results: `results/analysis/near_dup_vsfc.json`.