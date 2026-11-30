# Analysis plan (pre-registered) — Global rank sweep

Status: DRAFT, dated 2026-10-15.
Context: this plan belongs to the new topic direction (global rank); the original topic on the capacity need of individual layers has been replaced, see `docs/pivot_v2.md`. The labels H1–H3 below **do not** have the same meaning as H1–H7 of proposal version 4.
It counts as "locked" only when: (1) Dr. Huyên has reviewed it, (2) it is committed and tagged `analysis-plan-v1`, (3) before any Phase 1 run.
Any change after that is recorded in section 9 (Deviations).

---

## 1. Question and scope

In the XLM-R-base + LoRA + UIT-VSFC (sentiment) setting, does increasing the global LoRA rank (the same rank for 12 layers × 6 module types):

- (a) improve discrimination (Macro-F1)?
- (b) affect calibration (NLL), and how?
- (c) does that effect change between 3 and 6 epochs?

**Scope:** one model, one language, two training budgets. The second task (VSFC topic) is a replication, section 2.

---

## 2. Design

| Component | Value |
|---|---|
| Main cell | **R1**: UIT-VSFC sentiment, XLM-R-base, fixed split (12,780 / 1,598 / 1,599) |
| Rank (global) | {1, 4, 16, 32}, the same α/r = 2 (`alpha_pattern`), 12 layers × 6 modules |
| Budget | 3 and 6 epochs, the same seeds for both |
| Confirmatory seeds | **200–215 (16 seeds)**. Seeds 100–114 are not reused |
| Fixed hyperparameters | LR 2e-4, batch 32, max_len 128, warmup 10% + cosine, wd 0.01, clip 1.0, LoRA dropout 0.1 |
| Loss | **Unweighted cross-entropy** (matches the current code) |
| Precision | **bf16**, like all existing data and smoke test v2 (the T4 has no native bf16, so it may be emulated bf16; check `get_device_capability`, see `pivot_v2.md` section 8). Recorded in the CSV; not changed between runs of the same comparison; if switched to fp16, switch for the whole of Phase 1 and record it in section 9 |
| Evaluation | **Test is the primary metric.** Calibration is used only to fit the temperature (temperature scaling). Nothing is selected by test |
| Replication | R2: UIT-VSFC topic, 6 epochs, 4 ranks, seeds 300–307 (8 seeds), same analysis plan. **Condition:** topic labels are needed; `data/raw/*.csv` currently only has `text, label` (sentiment). If there are no topic labels, use AG News and state clearly that task and language are mixed (declare in section 9) |

Each (seed, rank, budget) is exactly one run.
The seed determines head/LoRA initialization, dropout and data order.
The split does not change with the seed → noise from choosing the training set is not in the seed variance (stated in the limitations).

---

## 3. Metrics

**Primary (test):**
- Macro-F1
- Unweighted NLL (mean cross-entropy on test)

**Secondary:**
- Accuracy, per-class F1
- NLL and ECE after temperature scaling (T fit on the calibration split of that same run)

**Note on the evaluation source:** Stage 1c and the pilot were evaluated on calibration, while the confirmatory family uses test (LR locked by calibration, nothing selected by test). Absolute F1 levels between the two sources cannot be compared directly; the effect of rank (the difference between ranks from the same source) can. Limitation: 2.6% of the test set has near-duplicates in train.

**Note:** NLL was chosen as a primary metric after the F1 results of Stage 1c had been seen (recorded in section 8). Therefore **H2 is a confirmation on new data**, not exploratory.

---

## 4. Confirmatory hypotheses (family H1–H3, Holm m = 3, α = 0.05)

Model: `metric ~ C(seed) + log2(rank)` (seed is a fixed block).
Total effect = coefficient × log2(32/1) = coefficient × 5.

| Code | Hypothesis | Test | Rule |
|---|---|---|---|
| **H1** | The total rank 1→32 effect on Macro-F1 is equivalent to 0 at 6 epochs | TOST, **δ = 0.01**, 90% CI from the t-distribution | Equivalent if p_holm < 0.05 |
| **H2** | NLL increases with rank at 6 epochs | Coefficient > 0, one-sided | Confirmed if p_holm < 0.05 |
| **H3** | The rank slope of Macro-F1 changes between 3 and 6 epochs | F-test of the `lr:C(epochs)` interaction (same seeds) | Significant if p_holm < 0.05 |

`code/analyze_global.py` defaults to `--delta_f1 0.01` (matches the plan). Sensitivity: re-run with `--delta_f1 0.005` and `0.0075`, with results labeled exploratory.

**Reasons for choosing δ = 0.01:**
- It is 1 point of Macro-F1 — a practically meaningful level when comparing PEFT methods.
- Power analysis (2026-10-15) with σ_F1 = 0.0081 shows δ = 0.005 is infeasible (maximum power 0.19 at N=16); δ = 0.01 reaches power 0.95 at N=16.
- **Additionally report sensitivity at δ ∈ {0.005, 0.0075, 0.01}** with a 90% confidence interval, not only a binary conclusion.

---

## 5. Exploratory analyses (uncorrected, labeled "exploratory")

- **E1:** Effect for each budget separately (3 and 6 epochs)
- **E2:** NLL and ECE after temperature scaling by rank
- **E3:** Per-class F1 by rank (the neutral class is only ~4%)
- **E4:** Comparison with the best epoch on calibration (from `epochwise/*.json`)
- **E5:** R2 replication (VSFC topic)
- **E6:** Heterogeneity between modules (from Stage 1c and later module runs): variance-component estimate of the slope with a CI

---

## 6. Sample size and stopping rule

**N = 16 seeds** for Phase 1a.
Reason: the power analysis shows N=12 only reaches NLL power = 0.772 (< 0.8); N=16 reaches 0.87.

**Split into 2 sessions to fit the Kaggle limit:**
- Session 1: seeds 200–207 (8 seeds, 64 runs)
- Session 2: seeds 208–215 (8 seeds, 64 runs)

**Stopping rule:**
- Do not analyze H1–H3 between the two sessions.
- After session 1, only `power_global_sweep.py` may be run to check the residual SD (without looking at effects).
- If the residual SD > 0.009 → extend to 20 seeds (216–219), record in section 9.
- If after N seeds the CI is wider than δ → report exactly "cannot conclude". Do not add seeds silently.

---

## 7. Failed runs and exclusions

- Runs that crash/NaN are re-run **with the same seed and the same configuration**.
- No run is dropped or replaced based on a metric value.
- Every re-run is recorded in section 9.

---

## 8. Log of analyses already performed on old data (exploratory, not used for confirmation)

| Date | Analysis | Data |
|---|---|---|
| 10-04 | Single-layer G1 (ICC, permutation), layer-group ICC, ANOVA family | pilot C1, 3 epochs, seeds 100–104 |
| 10-04/05 | Paired t-test per module, module ICC | `results_type.csv`, 3 epochs |
| 10-05 | Dose-response `intermediate.dense` (2 seeds); 3 vs 6 epochs | seeds 100, 105 |
| 10-14/15 | Stage 1c: Spearman, t-test, TOST (Holm), mixed model v2, LRT/F-test v3–v4 | 6 epoch, seed 105–109, 6 module × 4 rank |
| 10-15 | Pooled coefficients for F1/NLL by log2(rank); pooled comparison of 3 and 6 epochs | as above |
| 10-15 | Power analysis for the global sweep (`power_global_sweep.py`): residual SD of F1 = 0.0081, choice of δ and N | `stage1c_merged.csv` (only the residual SD and exploratory effects; seed 200+ data not used) |

**Exploratory results that need confirmation:**
- Pooled F1: -0.0013 [-0.0051, +0.0025]
- Pooled NLL: +0.0071 [+0.0035, +0.0107]
- Module × rank interaction: not significant (power unknown)

---

## 9. Deviations from the plan (filled in when they occur)

| Date | Change | Reason | Impact on conclusions |
|---|---|---|---|
|  |  |  |  |
|  |  |  |  |
|  |  |  |  |

---

## 10. Results permitted to be interpreted in advance

| Result | May say | May not say |
|---|---|---|
| H1 met, H2 met | In this setting, rank does not improve discrimination (within ±δ) and slightly worsens NLL | "Rank does not matter" in general |
| H1 not met, F1 coefficient clearly positive | Global rank has an effect; return to the question of per-module allocation | "Capacity need exists" (modules not yet checked) |
| H2 not met, H1 met | F1 is flat; the NLL effect is not confirmed | "Rank is harmless" |
| H3 met | Rank sensitivity depends on the training budget | A mechanism (slow convergence) without checking the LR and the best epoch |
| CI wider than δ | Insufficient evidence | "No effect" |
