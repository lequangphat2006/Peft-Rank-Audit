# PEFT Rank Audit

**Auditing the effect of global LoRA rank on discrimination and calibration**

*Does global LoRA rank improve Macro-F1, does it change NLL, and does the effect depend on the training budget?*

**Pre-registration:** [10.17605/OSF.IO/A2MN5](https://doi.org/10.17605/OSF.IO/A2MN5) (made public 2026-10-16)

**Code DOI:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24243707.svg)](https://doi.org/10.5281/zenodo.24243707)

> **Status (2026-10-18):** The confirmatory experiments (R1, B1, B2) and the post-hoc analyses (V1–V8, α sensitivity, AdaLoRA) are complete. The manuscript is being drafted. Every analysis designed after seeing the data is labeled "post-hoc" or "exploratory" and recorded in section 9 of the analysis plan.

## Introduction

Adaptive rank allocation methods (AdaLoRA, IGU-LoRA, StatLoRA) assign different ranks to different components of the model, based on the assumption that each component has its own measurable "capacity need". This project is a **pre-registered audit** that answers a more basic question: *what does increasing the global LoRA rank buy, and what does it cost?*

**Planned contributions:**

1. **Pre-registered equivalence testing (TOST)** for the effect of global rank on Macro-F1 and NLL, with a practical-significance threshold δ = 0.01 and an LR-per-rank selection rule recorded in advance.
2. **Identifying factors that can create a spurious "rank effect":** the learning-rate (LR) choice, fp16 precision, and the α = 2r coefficient. Each factor has a different level of evidence; see the Results section.
3. **Model dependence:** the conclusion on XLM-R does not transfer to PhoBERT.
4. **Honest reporting of negative results, test-sample uncertainty, and deviations from the registration.**

AdaLoRA was run as an **exploratory** baseline, with LR not tuned fairly, so it is not used to draw comparative conclusions.

---

## Main results (as of 2026-10-18)

Main setup (R1): XLM-R-base, UIT-VSFC, 16 seeds (200–215), 5 ranks {1, 4, 8, 16, 32}, 3 and 6 epochs, LR tuned per rank with the registered rule (160 runs). Aggregated numbers: `results/analysis/final_results.json`, `global_v1.json`, `v1b_h3_fixed.json`.

| Hypothesis | Result | Status |
|---|---|---|
| **H1** (F1 equivalence) | Total rank 1→32 effect on Macro-F1: −0.003, 90% CI [−0.008, +0.002]. TOST passes within δ = 0.01 (p_holm = 0.016), computed from between-seed variance. | Passes by seed; see the note on the test sample below |
| **H2** (NLL) | NLL increases with rank: total +0.005 (about 2%) at 6 epochs, p_holm = 0.014. Smaller than the practical threshold δ_NLL = 0.01. | Statistically significant, practically small |
| **H3** (rank × epoch) | Main branch (per-rank LR): interaction +0.017, raw p = 0.0023, p_holm = 0.0070. Fixed-LR 2e-4 branch: interaction −0.033 (4 ranks, 4 seeds). The two branches have **opposite signs**. | Not robust under the registered rule |

**Note on the test sample (V7).** The H1 confidence interval above reflects seed variance only. With a paired bootstrap over test samples (1,599 samples, logits of 16 seeds, 6 epochs), the total rank 1→32 effect is still −0.003 but the 90% CI is wider: [−0.014, +0.007], with the lower bound slightly past the −0.01 threshold. The result is almost unchanged on the test set with near-duplicates removed (1,539 samples): −0.004, 90% CI [−0.015, +0.007] (script: `code/analyze_h1_two_level.py`; details: `docs/analysis_plan_v2.3.2_amendment_Nov2026.md`). Therefore the conclusion "equivalent within δ = 0.01" holds for training variability, but is **not yet established once the noise from the test-set size is included**. Per-rank F1 has a 95% CI of about ±0.03, and neutral-class F1 about ±0.09 (≈ 67 test samples).

**Interpreting H3.** At a fixed LR, F1 increases with rank at 3 epochs (total +0.049), whereas in the per-rank-LR branch, the two ranks assigned the lowest LRs (8 and 32) do worse at 3 epochs. Because the LR was tuned at 6 epochs and then reused for 3 epochs, part of the rank × epoch interaction in the main branch is tied to how the LR was chosen and not only to rank. The fixed-LR branch has only 4 seeds and 4 ranks, so this is strong evidence but not yet a final conclusion.

**Model dependence (V4, B1, B2).**
- *PhoBERT (B1/V4, LR tuned with the same rule, 8 seeds):* increasing rank from 1 to 32 improves F1 by about +0.020 (from 0.799 to 0.819; 90% CI [+0.013, +0.028], TOST fails to show equivalence) and raises NLL by about +0.021. Most of the F1 gain is already reached at rank 16.
- *B2 (AG News, fixed LR 2e-4, 8 seeds):* F1 +0.009 (95% CI [+0.006, +0.012]), TOST fails.
- *XLM-R/UIT-VSFC (R1):* F1 equivalent by seed (H1).

**Numerical stability (V5, V5b).** At LR 1e-3, rank 16 and 32 configurations collapse (F1 < 0.25) even in fp32, so it is not just an fp16 problem. At LR 5e-4, rank 32 collapses in 2/3 seeds with fp16 but 0/3 with fp32 (seeds 400–402), so fp16 contributes to the stable-LR region of high ranks.

**α sensitivity (exploratory, 3 seeds).** At LR 2e-4, 6 epochs, the NLL difference (rank 32 minus rank 1) is positive with α = 2r (+0.029 / +0.003 / +0.035) and negative with α = fixed:16 (−0.020 / −0.0002 / −0.022) in all three seeds. The sign is consistent, but with n = 3 this only suggests that the NLL increase with rank in R1 is related to the α = 2r coefficient; it is not a conclusion.

**AdaLoRA (exploratory, LR not tuned, 3 seeds).** F1 is about 0.73 in the initial configuration and about 0.78 with orthogonal regularization turned off, versus 0.834 for LoRA rank 8. The cause of the remaining gap has not been diagnosed (pruning schedule, final rank budget, LR), so no conclusion is drawn that AdaLoRA is worse than global LoRA.

---

## EXT-1 extension (PhoBERT + LoRA, as suggested by the instructor)

Status: **protocol, code and tests prepared; GPU experiments not yet run**. Goal: PhoBERT + LoRA with all 5 ranks {1, 4, 8, 16, 32}, 16 seeds, 6 epochs, the same LR selection and evaluation procedure as XLM-R, and one confirmatory question on the model × rank interaction (E1).

| What to look at | File |
|---|---|
| Registered protocol (E1–E3, decision rule) | `docs/analysis_plan_v2.1_extension.md` |
| What is / cannot be made identical between the two models | `docs/ext_design_parity.md` |
| Step-by-step run, GPU time, checklist | `docs/ext_runbook.md`, `scripts/run_ext_phobert.sh` |
| OSF amendment text | `docs/ext_osf_amendment.md` |
| Analysis code | `code/ext_*.py` (tests: `python -m pytest code/test_ext_analysis.py -q`) |
| Preview results on old data (not confirmatory) | `results/ext/preview/` |

```bash
export DATA_P=...  DATA_X=...  NGPU=2
bash scripts/run_ext_phobert.sh preflight_pre   # then tune_base -> lr_rule_base -> tune_ext -> lr_rule_final -> final ...
```

## Known limitations

- The equivalence conclusion is solid only for XLM-R-base on UIT-VSFC and only with respect to between-seed variance; B1 (PhoBERT) and B2 give different results. No third task or model has been run through the full R1 procedure, and there is no decoder.
- The train/calibration/test split is fixed, so seed-based confidence intervals do not reflect variability from data splitting. The bootstrap over test samples (V7) shows that the H1 CI is wider than the seed-based confidence interval; see the section above.
- The fixed-LR (V1, V1b), fp32 (V5, V5b), α and AdaLoRA analyses are **post-hoc** or **exploratory**, designed after seeing the R1 data.
- AdaLoRA was run before it was registered and uses the rank-8 LR, not an LR tuned for AdaLoRA.
- The B cells (B1, B2) were originally run with a fixed LR of 2e-4; B1 was re-tuned in V4, B2 was not.

## Data

UIT-VSFC sentiment (Vietnamese Students' Feedback Corpus). The data is **not** distributed in this repo (`data/` is ignored in `.gitignore`); download it from the original source and place it in `data/vsfc_sent/` (`train.csv`, `calibration.csv`, `test.csv`).

- Train: 12,780 | Calibration: 1,598 | Test: 1,599
- Near-duplicates with the train set (TF-IDF char_wb 3–5-gram, cosine ≥ 0.95): Calibration 5.19%, Test 3.75% (60 samples).

## Run log

| Cycle | Date | Contents |
|---|---|---|
| 0–2 | 10-03 → 10-16 | Setup, pilot, change of research direction, OSF registration |
| 3 | 10-17 | LR tuning (69 runs), R1 confirmatory (160 runs), exploratory AdaLoRA |
| 4 | 10-18 | Post-hoc: V1/V1b (H3 at fixed LR), V4 (PhoBERT), V5/V5b (fp32), V6 (AdaLoRA), V7 (bootstrap over test samples), α sensitivity |

## Repo structure

```text
peft-rank-audit/
├── code/
│   ├── run_pilot.py             Training and sweeps
│   ├── run_adalora.py           AdaLoRA baseline (exploratory)
│   ├── analyze_global.py        H1-H3 analysis
│   ├── analyze_tuning.py        Per-rank LR selection
│   ├── analyze_tost_b1.py       TOST for B1 (PhoBERT; calls ext_analyze_phobert.py)
│   ├── ext_*.py                 EXT-1 extension (see docs/ext_runbook.md)
│   ├── analyze_v7_true.py       Bootstrap over test samples (per rank)
│   ├── analyze_v7_drop_dup.py   Check on the test set with near-duplicates removed
│   ├── analyze_h1_two_level.py  Two-level bootstrap for H1 (1,599 and 1,539-sample sets)
│   └── ...                      Other analysis scripts
├── docs/
│   ├── analysis_plan_v2.0.md    Pre-registered plan (section 9: deviations)
│   ├── analysis_plan_v2.1_extension.md  EXT-1 amendment (PhoBERT, E1–E3)
│   ├── limitations.md           Limitations
│   ├── exploratory_results.md   Results log (R1, B1, B2, V1-V8)
│   └── ...
├── results/
│   ├── global/                  R1 (160 runs) and logits (.npz)
│   ├── tuning/                  LR tuning (69 runs)
│   ├── adalora/                 Exploratory AdaLoRA
│   ├── v4_phobert/              LR tuning for PhoBERT (old)
│   ├── ext/                     EXT-1: preview + (to come) PhoBERT 5 ranks × 16 seeds results
│   └── analysis/                Aggregated JSON and plots
├── README.md
└── CHANGELOG.md
```

## How to run

**1. Set up the environment (Kaggle):**

```bash
pip uninstall -y torchao
git clone https://github.com/lequangphat2006/Peft-Rank-Audit.git
cd Peft-Rank-Audit
pip install -r requirements.txt
cd code
```

**2. Run R1 (confirmatory):**

```bash
python run_pilot.py \
  --data_dir /kaggle/input/datasets/lequangphat260206/peft-data \
  --cell R1 --sweep_global --ranks 1 4 8 16 32 --epochs_list 3 6 \
  --seeds 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 \
  --lr_map results/tuning/tuning_decision.json --precision fp16
```

**3. Analysis (run from the repo root):**

```bash
python code/analyze_global.py results/global/global_merged.csv --delta_f1 0.01
python code/analyze_v7_true.py        # bootstrap CI over test samples for each rank
python code/analyze_v7_drop_dup.py    # needs data/vsfc_sent/{train,test}.csv
python code/analyze_tost_b1.py        # TOST for PhoBERT
```

Environment used: peft 0.21.2, transformers 5.16.1, torch 2.13 (see `requirements.txt`).

## References

- Hu et al. (2022). LoRA. ICLR.
- Zhang et al. (2023). AdaLoRA. ICLR.
- Lee et al. (2026). Learning Rate Matters. arXiv:2602.04998.
- Biderman et al. (2024). LoRA Learns Less and Forgets Less. TMLR.

---

**Corresponding author:** Dr. Đinh Thị Hồng Huyên
**Co-author:** Lê Quang Phát
**Affiliation:** Faculty of Information Technology, Quy Nhon University


