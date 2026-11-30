# Analysis plan (pre-registered) — Global rank sweep, v2.0

Status: DRAFT. The tag `analysis-plan-v2.0-draft` is applied when this version is committed
(enough to start tuning). The tag `analysis-plan-v2.0` is applied after Dr. Huyên reviews it
(mandatory before any R1 run).
Any change after the v2.0 tag is recorded in section 9.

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
| Seeds for σ trial | 500–502 (3, each B cell) |
| Fixed hyperparameters | batch 32, max_len 128, warmup 10% + cosine, wd 0.01, clip 1.0, LoRA dropout 0.1 |
| Loss | **Unweighted** cross-entropy |
| Precision | **Fixed after checking the T4**; recorded in the CSV; not changed between runs of the same comparison |
| Evaluation | **Test** is the primary metric. Calibration is used only to choose the LR (tuning) and to fit the temperature |

### 2.2 B cells (level L: B1, B2; level C: B3–B5)

| Cell | Task | Model | Rank | Seed | Notes |
|---|---|---|---|---|---|
| B1 | VSFC sentiment | ViSoBERT or PhoBERT | {1, 4, 16, 32} | 300–307 | PhoBERT needs word segmentation |
| B2 | UIT-VSMEC | XLM-R-base | {1, 4, 16, 32} | 300–307 | VSMEC is smaller (~45% of VSFC) |
| B3 | VSMEC | ViSoBERT/PhoBERT | {1, 4, 16, 32} | 300–307 | Level C |
| B4 | English task | XLM-R-base | {1, 4, 16, 32} | 300–307 | AG News or SST-2 (~12k) |
| B5 | English task | RoBERTa-base | {1, 4, 16, 32} | 300–307 | Level C |

### 2.3 Run unit

Each `run_id` = hash of cell × rank × LR × alpha_mode × budget × seed.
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
- ΔW statistics: entropy-based effective rank, stable rank, Frobenius norm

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

**Relative δ (section 4.6 of v4.1):** δ stays absolute at 0.01 in every cell. Additionally report a sensitivity table of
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

---

## 6. Sample size and stopping rule

**N = 16 seeds (200–215)** for the main R1. Split into 2 batches:
- Batch 1: seeds 200–207 (8 seeds)
- Batch 2: seeds 208–215 (8 seeds)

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
- Ceiling (full FT) and floor (head-only)
- α sensitivity (2r vs fixed:16 vs rsLoRA) — level C
- Fixed-LR and second-best-LR branches
- 10 epochs and 20%/50% data (level L)
- OOD (level C, only when a dataset meeting the criteria exists in Phase 6)
- Effect for each B cell

**Pooled analysis across cells (exploratory):** forest plot, pooled estimate with CI (Hartung–Knapp), labeled descriptive. τ is not interpreted as a result.

---

## 8. Practical rule (recorded in advance)

**Form of the rule:** the smallest rank whose Macro-F1 is within δ = 0.01 of the best rank **and** whose NLL is not worse by more than δ_NLL = 0.01.

**Re-check:** leave-one-cell-out when there are ≥ 5 cells (level C). At level L, present it only as a descriptive suggestion.

---

## 9. Deviations from the plan (filled in when they occur)

| Date | Change | Reason | Impact on conclusions |
|---|---|---|---|
| 2026-10-16 | Phase 1 precision: fixed on **fp16** (instead of bf16) | T4 = SM 7.5, no native bf16. `torch.cuda.is_bf16_supported()` wrongly reports True (it only checks the CUDA version). Real benchmark: emulated bf16 21.9s/run, fp16 6.7s/run → **3.27× faster**. Phase 1 uses new seeds so it is not compared with old data | Does not affect conclusions; all Phase 1 runs use fp16 consistently; `resolve_precision` automatically picks fp16 when compute capability < 8.0 |
| 2026-10-16 | VSMEC: planned to download from github.com/uitnlp/UIT-VSMEC and upload as a separate Kaggle Dataset | `uitnlp/UIT-VSMEC` is not on the HF Hub (401); neither is `glue/sst2` | If not ready before 11-04: fallback `SetFit/ag_news` for B2-B4, record in limitations |
| 2026-10-16 | Full FT uses LR = 2e-5 (not LoRA's 2e-4) | LR 2e-4 makes full FT collapse (F1=0.22); LR 2e-5 is stable, NLL 0.202 better than 5e-5 (0.224) | The 5 full FT runs at LR 2e-4 are recorded in section 9 as failed |
| 2026-10-16 | The full FT reference uses LR = 2e-5 (not LoRA's 2e-4) | LR 2e-4 makes full FT collapse (F1=0.22). LR 2e-5 is stable (F1=0.85), NLL better than LR 5e-5 (0.202 vs 0.224) | The 5 full FT runs at LR 2e-4 are recorded as failed and not used |
| 2026-10-16 | Reference: Head-only (8 seeds) = 0.5879, Full FT LR 2e-5 (5 seeds) = 0.8486 | Ceiling/floor for the LoRA comparison | Does not affect the H1–H3 conclusions |
---

## 10. Results permitted to be interpreted in advance

| Result | May say | May not say |
|---|---|---|
| H1 met, H2 met | In the settings tried, rank does not improve discrimination (within ±δ) and slightly worsens NLL | "Rank does not matter" in general |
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

Kept unchanged from `analysis_plan.md` v1 (section 8) — see the old file.