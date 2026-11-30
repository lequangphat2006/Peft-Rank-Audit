# Limitations



Compiled from `analysis_plan_v2.0.md`, `pivot_v2.md`, `exploratory_results.md`.

Updated whenever more are found. Use as a source to cite when writing the paper.



---



## 1. Scope



- One model (XLM-R-base), one language (Vietnamese), one main task (UIT-VSFC 3-class sentiment).

- Fixed split — noise from choosing the training set is not in the seed variance.

- Encoders, text classification. No conclusions for decoders or large LLMs.



## 2. Data



- UIT-VSFC: the neutral class is ~4% of train (522 samples), ~67 test samples.

- Macro-F1 is dominated by the neutral class. δ = 0.01 on Macro-F1 ≈ 3 neutral samples (about 0.01 neutral F1 per corrected sample; corrected on 2026-11-29).

- Near-duplicate (TF-IDF char_wb 3-5 gram, cosine ≥ 0.95):

&#x20; - calibration: 5.19%

&#x20; - test: 3.75% (60 samples, leaving 1,539; the previous scan recorded 3.81% = 61 samples, see the section "Update 2026-11-29")

- The assumption "the leak affects all ranks equally" has not been checked (a higher rank may memorize more of the leak).



## 3. Design



- The LR is tuned once at 6 epochs and reused for 3 epochs (not re-tuned).

- The LR is fixed on the grid {1e-4, 2e-4, 5e-4, 1e-3} — the optimum may lie outside the grid, especially for rank 4 (F1 increases monotonically with LR).

- α = 2r (α/r = 2 fixed). The α sensitivity (fixed:16, rsLoRA) is at level C, not yet run.

- Full fine-tuning uses LR 2e-5 (different from LoRA). LR 2e-4 makes full FT collapse to the majority class.



## 4. Technical



- **Precision:** fp16 instead of bf16. T4 = SM 7.5 has no native bf16. `torch.cuda.is_bf16_supported()` wrongly returns True because of a PyTorch bug. Benchmark: emulated bf16 21.9s vs fp16 6.7s (3.27×).

- **3 configurations collapse in tuning seed 400:** rank 16 + LR 1e-3, rank 32 + LR 5e-4, rank 32 + LR 1e-3. F1 = 0.2207, NLL ≈ 0.837 (matches the entropy of the train classes).

- **Reference baselines** use a separate seed range (600–607 for head, 600–604 for full FT), not directly compared with R1.



## 5. Noise and power



- Residual SD 0.0081 measured from Stage 1c (calibration, 6 epochs, module-level, bf16).

- Not yet measured directly on test + fp16 + per-rank LR + global rank.

- Power 0.89 after Holm (N = 16, δ = 0.01). If the true SD is 25% larger (0.0101), power drops to ~0.60.

- The first 5 full FT runs used LR 2e-4 and collapsed — recorded in the deviations, not used.



## 6. Pre-registration



- Internal git tag (`analysis-plan-v2.0`) + OSF Preregistration (not a "Registered Report" or "AsPredicted").

- OSF Preregistration has no peer review before submission and does not bind a journal.

- Written after the exploratory data (module-level) had been seen. Not a blind pre-registration.

- However: the seed ranges are clearly separated (100–114 exploration, 200–215 confirmation), the commit hash is tagged, and there are no changes after tag v2.0.



## 7. Conclusion — what must not be said



- Do not say "rank does not matter" in general.

- Do not say "capacity need does not exist".

- Do not say "AdaLoRA/IGU-LoRA/BaRA/StatLoRA optimize on noise".

- Do not say "the first test".

- All comparisons are paired by seed, on the same test set. Do not generalize beyond the range tried.



## 8. Additional notes from internal peer review (2026-10-16)



The following points were recorded and handled at the design level, but need to be restated in the paper:



- **Basis for the change of direction:** the exploratory analyses of the old direction (Stage 1c) changed the rank of a single layer/module and did not measure global rank. The pooled F1 figure −0.0013 is not used to justify H1 (that is a testable hypothesis, not a belief).

- **Neutral F1 dominates:** Macro-F1 on VSFC is dominated by the neutral class (~4% of train, 67 test samples). Report per-class F1 together with a bootstrap on test.

- **LR tuned on F1, not on NLL:** H2 may be confounded with different LRs across ranks. Handled with the fixed-LR 2e-4 branch as a robustness check.

- **LR tuned with 1 seed (as of 2026-10-16):** seeds 401, 402 are being run to settle the LR per rank. The conclusion "the optimal LR differs between ranks" should only be stated once there are 3 seeds.

- **α = 2r ties rank to the step size:** the α sensitivity needs to be run early (level C) to separate the pure effect of rank from scaling.


## 9. Limitations newly found from tuning seed 400 (2026-10-17)

### 9.1. The LR grid touches the edge

The tuning seed 400 result (exploratory, 1 seed) shows that the optimal LR lies at the **grid edge** for 4/5 ranks:

| Rank | Optimum | Position |
|---|---|---|
| 1 | 2e-4 | inside the grid |
| 4 | 1e-3 | **upper edge** |
| 8 | 1e-4 | **lower edge** |
| 16 | 1e-4 (after the tie rule) | **lower edge** |
| 32 | 1e-4 | **lower edge** |

Consequence: without extending the grid, the conclusion "global rank does not help" could be wrong because the grid does not cover the true optimum for high ranks.

**Registered handling:** a one-step grid-extension rule (5e-5 at the lower edge, 2e-3 at the upper edge), recorded in `analysis_plan_v2.0.md` section 9 on 2026-10-17, **before reading the seed 401–402 results and before R1**. Limit: extend by only **one step**, no iteration.

### 9.2. Three collapsed runs in seed 400 — rank × LR interaction

3/20 tuning runs of seed 400 collapsed (calibration Macro-F1 ≈ 0.2207, matching majority-class prediction):

| Rank | LR | F1 (cal) | NLL (cal) |
|---|---|---|---|
| 16 | 1e-3 | 0.2207 | ~0.837 |
| 32 | 5e-4 | 0.2207 | ~0.837 |
| 32 | 1e-3 | 0.2207 | ~0.837 |

This is **evidence for a rank × LR interaction**: with α = 2r, a high rank has a larger ΔW amplitude and cannot tolerate a high LR. This interaction was not pre-registered for tuning seed 400, but is reported in section 7 (Secondary analyses) of plan v2.0 with the label "exploratory".

**Handling:** the 3 collapsed runs are **kept** in the tuning table and in the means used to choose the LR (not removed). The definition of "crash" (cal F1 < 0.25) was registered in section 9 on 2026-10-17, before R1. The crash rate by (rank, LR) will be reported in the appendix.

### 9.3. The definition of "crash" came after seed 400 was run

The definition of "crash" (< 0.25) was written after **seeing** the 3 collapsed runs of seed 400 — it is not a rule registered beforehand. This is a weakness of the exploratory direction, not of R1.

**Handling:** the definition was recorded in section 9 of `analysis_plan_v2.0.md` **before running R1**, with a handling rule for R1 (keep or drop). The tuning seeds (400–402) are exploratory data, not confirmatory data; the R1 seeds (200–215) had not yet been run.

### 9.4. The `--lr_map` patch after seed 400 was known

`run_pilot.py` gained `--lr_map` (LR per rank) on 2026-10-17, **after** seeing that seed 400 had different optimal LRs across ranks. This is technical infrastructure, not a design change — but it is recorded for transparency.

**Handling:** the patch is recorded in the CHANGELOG (Cycle 3b, commit `4148c0b`). Check: `run_pilot.py` keeps the same training logic between `6ef174b` (which ran seed 400) and the later commits — it only adds an `if lr_map is not None` branch, with no effect when `lr_map=None` (backward compat).

### 9.5. Matrix degeneracy in the H3 robustness branch (R1)

In the R1 analysis, the H3 robustness branch (using a fixed LR of 2e-4) hit a `SingularMatrixWarning` (the design matrix is rank-deficient), resulting in `F=inf, p=nan`.

**Cause:** R1 is the result of the LR-per-rank branch. Therefore, in the data file `global_merged.csv`, only rank 16 was run at LR 2e-4 (per tuning_decision.json). The other ranks (1, 4, 8, 32) were run at LR 1e-3, 5e-4, 1e-4, 5e-5. So the fixed-LR 2e-4 branch only has data for rank 16, giving degrees of freedom (df) = 0 and the coefficient cannot be estimated. 

**Handling:** 
- This is **missing data** in the robustness branch, not a "mass model collapse". 
- The main H3 branch (LR per rank) is fully solid: F = 9.613, raw p = 0.0023, p_holm = 0.0070.
- To fix this properly in the future, a robustness branch with all 5 ranks at LR 2e-4 will be run additionally (V1 — see the next plan).
### 9.6. Sensitivity of FP16 at the boundary

Experiment V5 (FP32, 1 seed) shows that the collapse at LR=1e-3 is inherent to the optimization. At LR=5e-4, Rank 32 is stable in FP32. However, because V5 has only run 1 seed (200) versus FP16 (seeds 400-402), no firm conclusion about the effect of FP16 can be drawn yet. Seed-paired data (V5b) is needed to confirm. The main result (R1) uses FP16 with a safe LR (5e-5), so it is not affected.

### 9.7. H3 is not robust to how the LR is chosen (Experiment V1)

The R1 result shows H3 is significant (p_holm = 0.007) with the rank × epoch interaction. However, the post-hoc experiment V1 (16 runs, 4 ranks, 3 epochs, fixed LR 2e-4) shows that when the LR is fixed, the F1 of Rank 8 and 32 recovers completely (from 0.805/0.799 to 0.827/0.842). This shows that the interaction in R1 is largely due to using the 6-epoch (tuned) LR for 3 epochs. Therefore, the correct conclusion is: **H3 is not robust**. The rank × epoch interaction depends on how the LR is chosen: the sign reverses between the LR-per-rank branch (+0.017) and the fixed-LR branch (-0.033).

## EXT-1: additional limitations (2026-10-26)
- The PhoBERT vs XLM-R comparison changes tokenizer, word segmentation, vocabulary, pre-training data and parameter count simultaneously; the model × rank interaction (E1) cannot be attributed to a specific architectural cause.
- The direction of the PhoBERT effect had been seen in B1/V4 before EXT-1 was registered; EXT-1 is a replication and extension test on new runs, not an independent discovery.
- Only one task (UIT-VSFC sentiment) has the full procedure; B2 (AG News) uses a fixed LR.
- H3 (rank × epoch) is tested only for XLM-R unless level P3 (PhoBERT 3 epochs) is run.
- Calibration (ECE, temperature scaling) and ΔW for PhoBERT exist only from the B1X run (the logits and ΔW of the old B1 are not saved in the repo).

## Final Limitations (Post-Review, 2026-11-15)
- T2 and T3 are post-hoc analyses (not registered). T3 used only 4 seeds, so power is low for effects below 0.02.
- T2_XLM is identical to R1 on 80/80 runs (F1, NLL, calibration columns equal to 6 decimals; seconds and git differ): E1 from B1X and T2 share XLM-R data and are not independent. Whether this was a bit-exact re-run has not been confirmed from logs.
- LR selection and confirmation ran in different sessions; PhoBERT shows a reproducible ~0.02 test-F1 (0.04-0.05 calibration-F1) session gap with the same code files and seeds. Cause undetermined (no Kaggle logs; PhoBERT word-segmented data and its hashes are not in the repository).
- PhoBERT: B1X ran before the registered one-step LR extension (`lr_map_best.json`: `extended: false` for ranks 8/16/32). 5e-5 ran after B1X results were seen. Same-session control (9 runs at 1e-4, seeds 400-402, calibration split) kept the LR map unchanged: differences +0.0205 / +0.0053 / +0.0190 vs threshold 0.005 (rank 16 only narrowly above). LRs 2e-4, 5e-4, 1e-3 come from an earlier, faster session than 5e-5.
- AdaLoRA was not tuned for LR; 3 seeds, one configuration. No mechanism claims.
- The data split is fixed, so test-set noise remains a boundary.

## Update 2026-11-29 (after the MJCS manuscript review)
The items below record where the paper and OSF were corrected after seeing all the results. Details and numbers: `docs/analysis_plan_v2.3.1_amendment_Nov2026.md` and `docs/analysis_plan_v2.3.2_amendment_Nov2026.md`.

- **Near-duplicates:** `code/analyze_v7_drop_dup.py` (char_wb 3-5 gram, cosine ≥ 0.95 with the train set) gives 60/1,599 test samples (3.75%), leaving 1,539; this is the set used for the sensitivity analysis. Plan v2.0 section 9 and `near_dup_vsfc.json` record 3.81% (61 samples) from a different scan; the one-sample difference is unexplained. On the 1,539 set, the mean Macro-F1 by rank (1, 4, 8, 16, 32) is 0.8356, 0.8430, 0.8313, 0.8379, 0.8325 (total slope-based effect ≈ −0.0037). The 90% two-level CI on this set (`code/analyze_h1_two_level.py`, 2,000 iterations, seed 12345): [−0.0147, +0.0070]; on 1,599 samples: [−0.0139, +0.0070]. Details in `docs/analysis_plan_v2.3.2_amendment_Nov2026.md`.
- **The two-level bootstrap for H1 is post hoc.** The plan only registered a two-level bootstrap for E1 (v2.1).
- **XLM-R second-best-LR branch (robustness condition 1 of plan v2.0 section 4):** total F1 effect +0.0417 (90% CI [+0.0043, +0.0791]), NLL −0.0165 (90% CI [−0.0535, +0.0205]). H1 does not keep its conclusion in this branch. Main cause: rank 1 at LR 2e-3 only reaches 0.801 versus 0.838 at the chosen LR; ranks 4–32 lie within 0.840–0.847 with no monotone trend. The conclusion about rank is therefore conditional on the LR map.
- **The fixed-LR and second-best-LR branches** are described in the plan as robustness checks, not registered tests.
- **EXT-1 was not on OSF until 2026-11-29.** `analysis_plan_v2.1_extension.md` (drafted 2026-10-26 in the repo) and the 2026-10-17 and 2026-10-26 lines of section 9 of v2.0 were only uploaded to OSF on 2026-11-29. Therefore E1–E3 are not preregistered in the strict sense; the drafting date can only be verified through the commit history. The author had seen the PhoBERT B1/V4 results before EXT-1, so E1 is a replication and extension test.
- **The one-step LR grid-extension rule** is dated 2026-10-17, after seeing seed 400 and before seeds 401–402; the v2.0 version on OSF (2026-10-16) does not have this line.
- **Manuscript corrections:** Table 3 (total Neutral F1 at 6 epochs = −0.0098; total Macro-F1 at 3 epochs = −0.0202); Table 6B (XLM-R F1 = 0.8389); "1–2 neutral samples" changed to "about 3".
- **Still open:** reconcile the number of "α check" runs in Table 9 (recorded 4 runs, designed 6).