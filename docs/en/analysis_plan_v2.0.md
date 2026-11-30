# Analysis plan (pre-registered) — Global rank sweep, v2.0

**OSF Pre-registration:** [https://osf.io/a2mn5/](https://osf.io/a2mn5/)
**DOI:** [10.17605/OSF.IO/A2MN5](https://doi.org/10.17605/OSF.IO/A2MN5)
**Submitted:** 2026-10-16 · **Status:** Public

Status: **OFFICIAL VERSION as of 2026-10-17**, tag `analysis-plan-v2.0`.

The tag was applied by the author with full decision authority from Dr. Huyên (see `docs/decisions.md`).

Any change after the tag is recorded in section 9 (Deviations).

Context: this plan belongs to the global LoRA rank topic; the original topic on the capacity need of individual layers has been replaced, see `docs/pivot_v2.md`. The labels H1–H3 below **do not** have the same meaning as H1–H7 of proposal version 4.

---

## 0. One-paragraph summary

Question: when the LR is tuned fairly for each rank, with α = 2r, on XLM-R-base with

UIT-VSFC, how does the global LoRA rank affect Macro-F1 and NLL on test,

and does the effect depend on the training budget (3 vs 6 epochs)?

H1–H3 are tested with TOST (δ = 0.01), a one-sided NLL coefficient, and an interaction F-test,

with Holm m = 3, α = 0.05. N = 16 seeds (200–215).

---

## 1. Question and scope

**Main question.** In the XLM-R-base + LoRA + UIT-VSFC sentiment setting, with the LR tuned

per rank and α = 2r:

- (a) Does increasing the global rank (the same rank for 12 layers × 6 modules) improve Macro-F1?

- (b) How does rank affect NLL (before and after temperature scaling)?

- (c) Does the effect change between 3 and 6 epochs?

**Secondary questions (level L):** Do 10 epochs and 20%/50% of the data change the conclusion?

Are F1/NLL on cells B1, B2 consistent?

**Scope.** Encoders, text classification. No conclusions for decoders, large LLMs,

or languages outside the set tried.

---

## 2. Design

### 2.1 Cell R1 (main)

| Component | Value |

|---|---|

| Task | UIT-VSFC sentiment (3 classes) |

| Model | FacebookAI/xlm-roberta-base |

| Split | Train 12,780 / Cal 1,598 / Test 1,599 (fixed) |

| Rank | {1, 4, 8, 16, 32} |

| α | 2r (`alpha_pattern`) |

| Target modules | 6/layer, 72 module |

| Budget | 3, 6 epochs (main); 10, 20%, 50% (level L, section 4.2) |

| Seed R1 | 200–215 (16) |

| Seed tuning | 400–402 (3) |

| Seed reference | 600–607 (head + full FT) |

| Seeds for σ trial | 500–502 (each B cell) |

| Fixed hyperparameters | batch 32, max_len 128, warmup 10% + cosine, wd 0.01, clip 1.0, LoRA dropout 0.1 |

| Loss | **Unweighted** cross-entropy |

| **Precision** | **fp16** (benchmark 2026-10-16: bf16 21.9s vs fp16 6.7s = 3.27× on T4 SM 7.5) |

| Evaluation | **Test** is the primary metric. Calibration is used only to choose the LR (tuning) and to fit the temperature |

**LR per rank:** fixed from the 3-seed tuning (400–402) on calibration. Selection rule in section 5.

**LR for full FT:** 2e-5 (different from LoRA; LR 2e-4 makes full FT collapse, see section 9).

### 2.2 B cells (level L: B1, B2; level C: B3–B5)

| Cell | Task | Model | Rank | Seed | Notes |

|---|---|---|---|---|---|

| B1 | VSFC sentiment | ViSoBERT or PhoBERT | {1, 4, 16, 32} | 300–307 | PhoBERT needs word segmentation |

| B2 | UIT-VSMEC | XLM-R-base | {1, 4, 16, 32} | 300–307 | VSMEC is not yet on the HF Hub; fallback `SetFit/ag_news` if needed |

| B3 | VSMEC | ViSoBERT/PhoBERT | {1, 4, 16, 32} | 300–307 | Level C |

| B4 | English task | XLM-R-base | {1, 4, 16, 32} | 300–307 | AG News (~12k) |

| B5 | English task | RoBERTa-base | {1, 4, 16, 32} | 300–307 | Level C |

### 2.3 Run unit

Each `run_id` = hash(cell, seed, rank, LR, alpha_mode, budget, method, data_fraction).

No overwriting. `run_pilot.py` resumes by `run_id`.

---

## 3. Metrics

**Primary (test):**

- Macro-F1

- Unweighted NLL (mean CE on test)

**Secondary:**

- Accuracy, per-class F1 (especially the neutral class ~4%)

- NLL and ECE after temperature scaling (T fit on the calibration split of that same run)

- Train loss per epoch

- ΔW statistics: effective rank (entropy), stable rank, Frobenius norm

**CI:** 95% for the main report; **90% for TOST** (equivalent to two one-sided tests at 0.05).

---

## 4. Confirmatory hypotheses (family H1–H3, Holm m = 3, α = 0.05)

Model: `metric ~ C(seed) + log2(rank)`. Total 1→32 effect = coefficient × log2(32/1) = coefficient × 5.

| Code | Hypothesis | Test | Rule |

|---|---|---|---|

| **H1** | The total rank 1→32 effect on Macro-F1 is equivalent to 0 at 6 epochs, **LR per rank** | TOST, δ = 0.01, 90% CI | Equivalent if p_holm < 0.05 |

| **H2** | NLL increases with rank at 6 epochs, **LR per rank** | log2(rank) coefficient > 0, one-sided | Confirmed if p_holm < 0.05 |

| **H3** | The rank slope of Macro-F1 differs between 3 and 6 epochs | F-test of the `lr:C(epochs)` interaction (same seeds) | Significant if p_holm < 0.05 |

**Three robustness conditions (must be reported alongside):**

1. **H1, H2 keep their conclusions when the second-best LR is used** (the second-highest LR by calibration, with a value different from the chosen LR).

2. **The main H3 branch is the LR-per-rank branch.** The fixed-LR 2e-4 branch is a **robustness check**, not a second test. H3 is considered robust only when the two branches have the same sign and the interaction estimate of the fixed branch lies within the 95% CI of the main branch.

3. **State clearly:** the LR is tuned only at 6 epochs and not re-tuned for 3 epochs.

**Reasons for choosing δ = 0.01:**

- 1 point of Macro-F1 — a practically meaningful threshold when comparing PEFT methods.

- Power with σ_F1 = 0.0081: δ = 0.005 is infeasible (maximum power 0.19 at N = 16); δ = 0.01 reaches 0.95.

- Additionally report sensitivity at δ ∈ {0.005, 0.0075, 0.01} with a 90% CI, labeled exploratory.

**Relative δ:** δ stays absolute at 0.01 in every cell. Additionally report a sensitivity table of

δ_cell = 0.01 × F1_cell / F1_R1 (F1 at rank 8, 6 epochs). State which cells change the conclusion.

---

## 5. LR selection rule (recorded in advance, used in Phase 1)

- For each rank, run the LR grid {1e-4, 2e-4, 5e-4, 1e-3} × seeds {400, 401, 402}, 6 epochs, **on calibration**.

- Choose the LR with the highest mean calibration Macro-F1 (mean over 3 seeds).

- **Tie threshold: 0.005.** Two LRs are considered tied if the difference in means is < 0.005. When tied, choose the **smaller** LR.

- **Second-best LR:** the LR with a value different from the chosen LR and the second-highest calibration Macro-F1, even when the two LRs are tied.

- Report the full tuning table in the appendix.

- **Do not adjust the threshold after seeing the data.** If the threshold turns out to be unsuitable, keep it and record it in section 9.

The 0.005 threshold ≈ one seed-based standard error with residual SD 0.0081 and 3 seeds (0.0081/√3 ≈ 0.0047).

**Gate A (after tuning):**

- (a) If the optimal LR shifts with rank → every later phase uses the LR per rank.

- (b) If at the tuned LR, rank 1→32 already differs by ≥ δ on calibration → continue anyway, but the story changes to "when does rank matter".

- (c) If flat → continue with the design as planned.

**Seed 400 result (exploratory, not final):** the optimal LR differs between ranks ({1e-4, 2e-4, 1e-3}). 3 runs collapse at ranks 16/32 with LR ≥ 5e-4. Details in `docs/exploratory_results.md` section 10.

---

## 6. Sample size and stopping rule

**N = 16 seeds (200–215)** for the main R1. Split into 2 batches:

- Batch 1: seeds 200–207 (8 seeds, 64 runs)

- Batch 2: seeds 208–215 (8 seeds, 64 runs)

**Stopping rule:**

- Do not analyze H1–H3 between the two batches.

- After batch 1, only run `power_global_sweep.py` to check the residual SD.

- If the residual SD > 0.009 → extend to 20 seeds (216–219), record in section 9.

- If after N seeds the CI is wider than δ → report exactly "cannot conclude".

---

## 7. Secondary analyses (specified in advance, reported with CIs, not asserted by p-values)

- Effect for each budget (3 and 6 epochs separately)

- NLL/ECE after temperature scaling

- Per-class F1

- Convergence curves (train loss per epoch)

- ΔW: effective rank, stable rank, Frobenius norm versus nominal rank

- Ceiling (full FT LR 2e-5) and floor (head-only)

- α sensitivity (2r vs fixed:16 vs rsLoRA) — level C

- Fixed-LR and second-best-LR branches

- 10 epochs and 20%/50% data (level L)

- OOD (level C, only when a dataset meeting the criteria exists)

- Effect for each B cell

- **Rank × LR interaction** (from tuning seed 400): 3 collapses at rank 16/32 + high LR

**Pooled analysis across cells (exploratory):** forest plot, pooled estimate with CI (Hartung–Knapp), labeled descriptive. τ is not interpreted as a result.

---

## 8. Practical rule (recorded in advance)

**Form of the rule:** the smallest rank whose Macro-F1 is within δ = 0.01 of the best rank **and** whose NLL is not worse by more than δ_NLL = 0.01.

**Re-check:** leave-one-cell-out when there are ≥ 5 cells (level C). At level L, present it only as a descriptive suggestion.

---

## 9. Deviations from the plan (filled in when they occur)

| Date | Change | Reason | Impact on conclusions |

|---|---|---|---|

| 2026-10-16 | Phase 1 precision: fixed on **fp16** (instead of bf16) | T4 = SM 7.5, no native bf16. `torch.cuda.is_bf16_supported()` wrongly reports True. Benchmark: bf16 21.9s/run, fp16 6.7s/run → 3.27× | Does not affect conclusions; all Phase 1 runs use fp16 consistently |

| 2026-10-16 | The full FT reference uses LR = 2e-5 (not LoRA's 2e-4) | LR 2e-4 makes full FT collapse (F1=0.22). LR 2e-5 is stable (F1=0.85, NLL=0.202) | The 5 full FT runs at LR 2e-4 are recorded as failed and not used |

| 2026-10-16 | Full decision authority from Dr. Huyên | She delegated | No effect; tag analysis-plan-v2.0 applied by the author |

| 2026-10-16 | VSMEC is not on the HF Hub (401); neither is glue/sst2 | Dataset is not public | Fallback `SetFit/ag_news` for B2–B4 if the upload is not ready in time |
| 2026-10-16 | Near-dup QC: use TF-IDF char_wb (3-5) instead of word-level | Stronger method; result: cal 5.19%, test 3.81% at cosine ≥ 0.95 | Conclusions unchanged; recorded in limitations |

| 2026-10-17 | Added an LR-grid extension rule of exactly one step beyond the edge (5e-5 at the lower edge, 2e-3 at the upper edge) for a rank whose chosen LR (after the tie rule) lies on the grid edge after 3 tuning seeds; 3 seeds 400–402, same tie threshold 0.005; no extension beyond one step | Seed 400 (exploratory, seen before registration) gave optima at the edge: rank 4 at 1e-3, ranks 8/16/32 at 1e-4. The rule was written before reading the seed 401–402 results. Tuning seeds are not confirmatory data, and R1 (seeds 200–215) had not been run | Reduces bias from the narrow grid; does not touch confirmatory data |
| 2026-10-17 | Added sensitivities for H1: (i) a direct TOST on the mean rank 32 minus rank 1 difference, δ = 0.01, 90% CI; (ii) a comparison of the linear log2(rank) model with the categorical-rank model (nonlinearity test). The registered H1 remains the primary analysis | Roadmap v4.1 and plan v2.0 define the H1 estimand differently | The primary analysis is unchanged; the two sensitivities are clearly labeled |
| 2026-10-17 | Definition of a "crashed" run: calibration Macro-F1 < 0.25 (predicts the majority class, F1 ≈ 0.2207). Crashed runs are kept in the tuning table and in the means used to choose the LR; report the crash rate by (rank, LR). The handling rule for R1 is recorded separately, before R1 | 3 crashed runs at seed 400 (rank 16 + 1e-3; rank 32 + 5e-4, 1e-3) | Does not affect the registered LR selection rule |
| 2026-10-17 | Tuning shard-merge procedure: seed 400 (20 runs executed at commit 6ef174b, `run_pilot.py` unchanged versus dd8be95) is placed only in `tuning_gpu0.csv`; dedupe by `run_id`, assert 60 rows | Avoid double-weighting seed 400 | No effect if done correctly |
| 2026-10-17 | Added a decision rule for the post-hoc experiment V1
| 2026-10-17 | Recorded experiment V1 (16 runs, fixed LR 2e-4, 3 epochs, seeds 200-203) and V5 (6 runs, FP32, seed 200) | The V1 result indicates H3 is confounded by LR. The V5 result shows the collapse at LR=1e-3 is inherent. | Downgrade the H3 conclusion to "not yet robust". Add V1b (6 epochs, fixed LR) and V5b (FP32, seeds 400-402) to settle it. |
 (separating LR from rank in H3) | A reviewer pointed out that H3 may be confounded by LR (ranks 8 and 32 have the smallest LRs so they underfit easily at 3 epochs). Re-ran ranks 1, 4, 8, 32 at 3 epochs with fixed LR 2e-4 (16 runs). Rule: (1) If the rank × epoch interaction disappears -> "The interaction arises from choosing the LR per rank". (2) If it remains -> "Rank sensitivity depends on the budget" (keep H3). (3) If the sign reverses -> H3 is not robust. This analysis is labeled "added after seeing the data". | Strengthens the robustness of H3 |


| 2026-10-26 | The EXT-1 extension (PhoBERT 5 ranks × 16 seeds, LR procedure as for XLM-R, confirmatory family E1–E3) is registered in **`docs/analysis_plan_v2.1_extension.md`** (v2.0 is not edited) | Proposal of the supervising instructor: align the experimental design between PhoBERT and XLM-R | Adds a two-model comparison question; does not change H1–H3 for XLM-R |

---

## 10. Results permitted to be interpreted in advance

| Result | May say | May not say |

|---|---|---|

| H1 met, H2 met | In this setting, rank does not improve discrimination (within ±δ) and slightly worsens NLL | "Rank does not matter" in general |

| Gate A: F1 increases with rank at the tuned LR | The conclusion about rank depends on how it is tuned; comparing ranks under one common LR may be biased | "Low rank is always enough" |

| NLL disappears after temperature scaling | The NLL portion is due to overconfidence, not capacity | A mechanism without checking ΔW and convergence |

| H3 met in both branches | Rank sensitivity depends on the budget | "Low rank is merely slower" (without 10 epochs) |

| H3 met in only one branch | The interaction is not robust to how the LR is chosen | A conclusion about the budget |

| Large heterogeneity between cells | The effect depends on the task or the model | "A single general rule" |

| CI wider than δ | Insufficient evidence | "No effect" |

---

## 11. Operating rules

- NaN runs are still kept, counted and reported. Seeds are not replaced. A sensitivity analysis excluding them is provided.

- No seeds are added outside the stopping rule.

- Every change is recorded in section 9 with a reason and date.

- The main δ stays absolute at 0.01 in every cell; the σ of each cell is used to compute power, not to change δ.

---

## 12. Log of analyses already performed on old data (exploratory, not used for confirmation)

| Date | Analysis | Data |

|---|---|---|

| 10-04 | Single-layer G1 (ICC, permutation), layer-group ICC, ANOVA family | pilot C1, 3 epochs, seeds 100–104 |

| 10-04/05 | Paired t-test per module, module ICC | `results_type.csv`, 3 epochs |

| 10-05 | Dose-response `intermediate.dense` (2 seeds); 3 vs 6 epochs | seeds 100, 105 |

| 10-14/15 | Stage 1c: Spearman, t-test, TOST (Holm), mixed model v2, LRT/F-test v3–v4 | 6 epoch, seed 105–109, 6 module × 4 rank |

| 10-15 | Pooled coefficients for F1/NLL by log2(rank); pooled comparison of 3 and 6 epochs | as above |

| 10-15 | Power analysis for the global sweep (`power_global_sweep.py`): residual SD of F1 = 0.0081, choice of δ and N | `stage1c_merged.csv` |

| 10-16 | Reference baselines: head-only (8 seed, F1=0.5879), full FT (5 seed, LR 2e-5, F1=0.8486) | seed 600–607, 600–604 |

| 10-16 | Tuning seed 400 (20 runs): optimal LR differs between ranks; 3 collapses at rank 16/32 + LR ≥ 5e-4 | seed 400, calibration |

| 2026-10-18 | Recorded an additional (post-hoc) analysis: Alpha sensitivity (fixed:16). | Check whether the conclusion depends on the alpha = 2r coefficient. | F1 is equivalent across ranks. The NLL increase in R1 is due to the 2r coefficient, not the nature of rank. |


---

## 13. Contact

- **Corresponding author:** Dr. Đinh Thị Hồng Huyên

- **Co-author:** Lê Quang Phát

- **Affiliation:** Faculty of Information Technology, Quy Nhon University

- **Decision authority:** Dr. Huyên delegated to the lead author (2026-10-16)
