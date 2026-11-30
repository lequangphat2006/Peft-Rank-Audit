# Changelog

## 2026-11-29 - English translation of the repository

- Documentation, code comments and console messages translated to English; computations and results are unchanged.
- Pre-registered documents stay in the original Vietnamese in docs/, with English translations in docs/en/.
- JSON keys seed_sensitivity_* written by code/ext_analyze_phobert.py now carry English labels (e.g. "first 4 seeds"); results/ext/preview/preview_analysis_phobert_legacy.json updated to match.
- Fixed a docstring typo in scripts/merge_results.py that made the file unparseable.

## 2026-11-29 — Two-level interval for H1 on the 1,539-sample set

- Added `code/analyze_h1_two_level.py` and `results/analysis/h1_two_level_1539.txt`. Two-level 90% CI of the total rank 1→32 effect: [−0.0139, +0.0070] (1,599 samples), [−0.0147, +0.0070] (1,539 samples).
- Corrected the interval [−0.013, +0.006] in the README, docs and manuscript to [−0.014, +0.007] (1,599) and [−0.015, +0.007] (1,539). The old figures could not be reproduced (the original script is not in the repo). The conclusion is unchanged: equivalence is not established once test-sample noise is included.
- Added `docs/analysis_plan_v2.3.2_amendment_Nov2026.md`; `docs/analysis_plan_v2.3.1_amendment_Nov2026.md` is left unchanged to match the version on OSF.
- `docs/calibration-and-fixes.md` is the old review log, left unchanged.


## 2026-10-26 — Cycle 5 (Preparing the EXT-1 extension as suggested by the instructor)

### Added (no GPU experiments run yet; only preparation, testing and publication of the protocol)
- **Protocol:** `docs/analysis_plan_v2.1_extension.md` (registers the E1–E3 confirmatory family, robustness branches, decision rule), `docs/ext_design_parity.md`, `docs/ext_runbook.md`, `docs/ext_osf_amendment.md`. Section 9 of `analysis_plan_v2.0.md` gained one reference line; v2.0 itself was not edited.
- **Code:** `code/ext_common.py`, `ext_preflight.py`, `ext_lr_rule.py`, `ext_merge.py`, `ext_analyze_phobert.py`, `ext_confirmatory.py`, `ext_calibration.py`, `ext_deltaw.py`, `ext_alpha.py`, `ext_make_figures.py`, `analyze_tost_b1.py` (the README mentioned it but the previous version had no file), `test_ext_analysis.py` (14 tests).
- **Operations:** `scripts/run_ext_phobert.sh` (stages: tune → LR rule → main run → robustness → analysis).
- **Preview:** `results/ext/preview/` (old data only, not confirmatory results).

### Findings during review (to handle before running)
- `results/v4_phobert/phobert_lr_map.json` **is missing rank 8** → `run_pilot.py` skips rank 8 without reporting an error.
- The old PhoBERT LR grid {1e-4, 2e-4, 5e-4} differs from XLM-R's; rank 32 picked 1e-4 at the lower edge; the old tuning seeds (300–302) overlap the main-run seeds.
- B1/V4 logits and ΔW are not in the repo → must be re-run (cell B1X) for the paired bootstrap and calibration.

### Erratum for the Cycle 4 entry below
- The statement "Evidence of the model's dependence on the protocol (model-protocol dependence)" overstates the case: there are only two models that differ simultaneously in tokenizer, word segmentation, vocabulary, pre-training data and size. The correct wording: "the effect of rank depends on the model" (requires E1).
- The statement "H3 is not robust under a fixed LR (the interaction sign is reversed)" **contradicts** the README and the analysis plan: the two LR branches give interactions of **opposite sign** (+0.017 and −0.033) and the README concludes "not robust under the registered rule". The README is taken as the standard.


## 2026-10-18 — Cycle 4 (All P1 & P2 experiments completed)

### Completed
- **V4 (PhoBERT tuning):** Swept the LR grid and re-ran B1 with 8 seeds. Key finding: PhoBERT has a different rank interaction from XLM-R under automatic LR tuning (F1=0.819) whereas XLM-R only needs rank 1. Evidence of model-protocol dependence.
- **V6 (AdaLoRA diagnosis):** Turning off orthogonal regularization raised F1 from 0.73 to 0.78, but it still loses to LoRA Rank 8 (0.834).
- **V1b, V5b:** Finished 6 epochs with fixed LR and FP32. Result: H3 is not robust under a fixed LR (the interaction sign is reversed).

### Status
- All experiments (R1, B1, B2, AdaLoRA, V1-V8) are 100% complete.
- The dataset is ready for writing the manuscript.

## 2026-10-17 — Cycle 3b (Patch `run_pilot.py` cho LR per rank)

### Changes

`code/run_pilot.py` adds `--lr_map <path>` (JSON `{rank: lr}` or `{rank: {"best_lr": lr}}`). When provided, each rank uses the LR from the map instead of `--lr`/`--lr_list`. When not provided, the old behavior is kept (cross product of ranks × lr_list).

### Reason

Phase 1 needs to run ranks {1, 4, 8, 16, 32} with a **different LR per rank** (from `tuning_decision.json`). Before the patch, `run_pilot.py` only had `--lr` (one value) and `--lr_list` (cross product with ranks). Running all 5 ranks in a single command requires adding `--lr_map`.

### Patch location

- Line ~386: add `ap.add_argument("--lr_map", ...)` after `--lr_list`.
- Function `build_jobs`: read `args.lr_map` (if present), set `lr_map = {int(k): float(v["best_lr"])}`; set `lr_list = [None]` so the outer loop runs once.
- Inner function `add()`: if `lr_map` is present → look up `lr_map.get(rank)`; a rank not in the map → skip (no job added).

### Test (local, 2026-10-17)

- `py_compile` passes; `--help` shows `--lr_map`.
- Test with `_inbox/_test_decision.json` (5 ranks from seed 400): 5 jobs, each rank has the correct LR.
- Backward-compat test (`lr_map=None`): 4 jobs as the old cross product.

### Impact

- **Does not affect** the old tuning commands (no `--lr_map` passed → behavior unchanged).
- **Does not affect** the old seed 400 (run before the patch; `run_id` is unchanged because `run_pilot.py` did not change between `6ef174b` and this commit in the `run_id` computation).
- R1 (seeds 200-215) will use `--lr_map tuning_decision.json`.

## 2026-10-17 — Cycle 3 (Locked down before Phase 1)

### Analysis plan v2.0 — section 9 (Deviations)

Four new lines in `docs/analysis_plan_v2.0.md` section 9, recorded **before reading the seed 401–402 results and before R1**:

1. **LR grid extension rule**: exactly one step beyond the edge (5e-5 at the lower edge, 2e-3 at the upper edge) for a rank whose chosen LR (after the tie rule) touches the grid edge after 3 tuning seeds. No extension beyond one step.
2. **H1 sensitivity**: (i) a direct TOST on the mean rank 32 minus rank 1 difference, δ = 0.01, 90% CI; (ii) a test of nonlinearity of `log2(rank)` versus categorical rank. The registered H1 remains the primary analysis.
3. **Definition of a "crashed" run**: calibration Macro-F1 < 0.25 (predicts the majority class, F1 ≈ 0.2207). Crashed runs are **kept** in the tuning table and in the means used to select the LR; the crash rate is reported by (rank, LR).
4. **Tuning shard-merge procedure**: seed 400 is placed only in `tuning_gpu0.csv`; dedupe by `run_id`; assert 60 rows before running analyze_tuning.

### Fixes to the morning plan of 10-17

- Cell 1 in the old instructions copied seed 400 into both files → 80 rows. Fix: **gpu0 only**; the merge also adds `drop_duplicates("run_id")` + assert 60.
- The correct expected log line is `<N> jobs in this shard, <X> already done, <Y> to run`, not `[run_pilot] skip`.

### Cross-commit consistency note

`run_pilot.py` is **unchanged** between commit `6ef174b` (ran seed 400) and `dd8be95` (current) — checked with `git diff --stat 6ef174b dd8be95 -- code`. Therefore the 20 old seed 400 runs and the 40 new seed 401–402 runs used the same training code. The `git` column in the CSV shows two different hashes — this is metadata, not an inconsistency.

### New documents

- `docs/exploratory_results.md` section 10.2: seed 400 LR grid table (5 ranks × 4 LRs), optimum touches the edge at rank 4 (upper) and ranks 8/16/32 (lower).
- `_inbox/kaggle_cells_1017.py`: the fixed Kaggle cells of the morning of 10-17 (not committed).

### Still open

- OSF: consider an update/addendum for the 4 lines of section 9 (per the current OSF procedure).
- Confirmation from Dr. Huyên on the grid extension rule (section 9, line 1).

## 2026-10-15 — Cycle 2b (Change of research direction and document alignment)

### Decision
The topic moved from "can the capacity need of a layer/module be measured, is it stable and transferable?" to "what does global LoRA rank do to Macro-F1 and NLL, and does it depend on the training budget (3 vs 6 epochs)?". This is a change outside the original plan, not a fallback branch. Reasons, detailed comparison, hypothesis mapping and open items: see `docs/pivot_v2.md`. Status: internal proposal.

### Basis
- Pilot C1 (125 runs): G1 NO-GO at the layer level (power 4.6%).
- Layer groups (ICC 0.03) and module types (max ICC 0.26) are negative with 5 seeds.
- Stage 1a (ρ = 0.88, 2 seeds) did not replicate in Stage 1c (ρ = 0.008, 5 seeds); the gap shrinks ~6× at 6 epochs.
- Pooled exploratory: F1 −0.0013 [−0.0051, +0.0025], NLL +0.0071 [+0.0035, +0.0107].

### Document alignment
- `README.md`: rewritten for the new direction; loss stated correctly (unweighted CE); pilot stated correctly as 3 epochs; added the `docs/` structure.
- `docs/analysis_plan.md`: bf16 stated correctly (T4 has no native bf16); added topic-label condition for R2; separated the evaluation sources (test vs calibration); noted that H1–H3 labels coincide with version 4.
- `docs/roadmap_v2.md`: 12 seeds/96 runs changed to 16 seeds/128 runs (matches analysis_plan), δ 0.005 changed to 0.01, cost recomputed (~32 GPU-hours, 170 runs); marked steps 0.1, 0.5, 0.6 as done.
- `docs/decisions.md`: fixed the loss; recorded test as the primary metric of the confirmatory family; recorded Stage 1 results and the current direction; Stage 1d not run.
- `docs/workflow.md`: `.sh` changed to `.ps1` following `scripts/`.
- `code/analyze_global.py`: default `--delta_f1` changed from 0.005 to 0.01. No logic change.
- Added `docs/pivot_v2.md`.

### Archived so the old direction's details are not lost
- `docs/archive/proposal_v4_capacity_need.md`, `docs/archive/spec_v2_pilot_and_grid.md`: markdown versions of the two Word files (formulas unchanged), `docs/archive/README_pre_pivot.md`: the old README.
- `docs/exploratory_results.md`: pilot data and notes, Stage 1a–1c; explicitly notes that the overly strong draft sentences in the CHANGELOG are not to be used in the paper.

### Open items
1. Dr. Huyên to review; commit and `git tag analysis-plan-v1` before running Phase 1.
2. Check precision on the T4 (`get_device_capability`).
3. Topic labels for R2 (the raw file only has sentiment) or switch to AG News.
4. Project title (section 6 of `pivot_v2.md`).


## 2026-10-15 — Cycle 2a (Smoke test v2 — PASS)

### Purpose
Confirm that `run_pilot.py` v2 runs correctly on a Kaggle T4 with the global sweep configuration.

### Setup
- Cell: SMOKE
- Config: `--sweep_global --ranks 1 32 --epochs_list 3 --seeds 900`
- Model: FacebookAI/xlm-roberta-base
- Precision: **bf16** (native T4)
- Batch 32, LR 2e-4, max_len 128
- Eval file: test.csv (not changed yet)

### Actual Kaggle environment
- torch 2.11.0+cu128
- transformers 5.16.1
- peft 0.20.0
- GPU: Tesla T4

### Results

| Metric | Rank 1 | Rank 32 | Ratio |
|---|---|---|---|
| Test Macro-F1 | 0.8141 | 0.8442 | — |
| Test NLL | 0.2408 | 0.2064 | — |
| Cal Macro-F1 | 0.7742 | 0.7963 | — |
| Cal NLL | 0.2181 | 0.2024 | — |
| LoRA params | 165,888 | 5,308,416 | **32.0×** |
| Seconds | 398 | 468 | — |

### Artifacts (verified)
- `smoke.csv` (2 rows)
- `epochwise/*.json` (3 epochs/run)
- `logits/*.npz` (eval + cal logits + gold)
- `meta.jsonl` (env info)

### Conclusions
- ✅ Code v2 works correctly
- ✅ Logits + epochwise logging complete
- ✅ Param ratio exactly 32.0
- ✅ Time ~400s/run matches the estimate

### To settle before the global sweep
- Change to `--eval_file calibration.csv` for the primary (aligned with Stage 1c)
- test.csv is only reported at the end
- Record in `docs/analysis_plan.md`

**Resolved (2026-10-15, Cycle 2b):** the analysis plan chooses **test** as the primary metric of the confirmatory family (LR locked by calibration, nothing selected by test); calibration is only used to fit the temperature. The note "Precision: bf16 (native T4)" above is wrong: the T4 has no native bf16; `meta.jsonl` only says `bf16` on Tesla T4 (possibly emulated). Still open, see `docs/pivot_v2.md` section 8.

## 2026-10-15 — Cycle 1h (Stage 1c — full dose-response, 6 modules × 4 ranks × 5 seeds)

### Results

**Spearman rho (dose-response):** No module is significant (Holm m=6, all p_holm = 1.000).

**Paired t-test rank 32 vs rank 1:** No module is significant (Holm m=6, all p_holm = 1.000).

**The `intermediate.dense` signal from Stage 1a (rho=0.878) disappears at 5 seeds (rho=0.008).**
→ Stage 1a was a fluke, not a real signal.

**Best rank per module is scattered:** query=4, key=1, value=4, attn_out=16, inter_ffn=4, out_ffn=32.
→ Random pattern, no dose-response.

### Conclusions

**Negative result at all 3 resolutions:**
- Single-layer (12): ρ = 0.0
- Layer group (3): ICC = 0.03
- Module type (6): rho n.s., delta n.s.

**Capacity need cannot be measured at any resolution with a realistic training budget.**

### Implications for the paper

"The scores used in AdaLoRA/BaRA/IGU-LoRA may be optimizing on noise."

Paper narrative: "Is Capacity Need a Measurable Module Property? A Negative Result."

### File
- `results/pilot/stage1c_merged.csv` (120 rows)
- `results/analysis/G1_stage1c.json`

### Next
- Power analysis cho Stage 1c
- TOST equivalence test (δ = 0.01)
- Decision: write the paper or run Stage 2

## 2026-10-14 — Cycle 1g (Stage 1c Session 1 — ranks 1,16)

### Results
- 60 jobs, 6 modules × 2 ranks × 5 seeds × 6 epochs
- File: `results/pilot/stage1c_s1_results.csv`

### Paired delta (rank16 - rank1):

| Module | Mean | Std |
|---|---|---|
| attention.output.dense | +0.0070 | 0.0044 |
| output.dense | +0.0007 | 0.0075 |
| attention.self.query | -0.0009 | 0.0085 |
| attention.self.key | -0.0001 | 0.0135 |
| attention.self.value | -0.0095 | 0.0095 |
| intermediate.dense | +0.0041 | 0.0186 |

### Observations
- `intermediate.dense` loses its signal at rank 16 (delta +0.004 vs +0.020 at rank 32, Stage 1a)
- `attention.output.dense` shows a stable signal (all 5 seeds positive)
- `attention.self.value` has a negative delta (rank 16 hurts)
- → Supports the underfitting-artifact hypothesis for `intermediate.dense`

### Next
- Run Session 2 (ranks 4, 32) to complete the dose-response

## 2026-10-05 — Cycle 1f (Stage 1b — 6-epoch test)

### Results

intermediate.dense, 3 vs 6 epochs:

| Seed | Rank | 3-ep F1 | 6-ep F1 | 3-ep Δ | 6-ep Δ |
|---|---|---|---|---|---|
| 100 | 1 | 0.7956 | 0.8131 | — | — |
| 100 | 32 | 0.8129 | 0.8162 | +0.017 | +0.003 |
| 105 | 1 | 0.7877 | 0.8043 | — | — |
| 105 | 32 | 0.8101 | 0.8082 | +0.022 | +0.004 |
| **Mean** | | | | **+0.020** | **+0.0035** |

### Findings

The gap between rank 1 and rank 32 **shrinks 6×** when epochs go from 3 → 6.

Interpretation: the "capacity need" signal at 3 epochs is largely an **underfitting artifact**. With 6 epochs, rank 1 converges almost to rank 32.

### Implications for the paper

The "capacity need" measured at 3 epochs is not a module property, but an **artifact of the training budget**.

Rank allocation based on scores measured at 3 epochs may be wrong when the training budget changes.

### Secondary NLL
- 6-epoch NLL is worse than 3-epoch for most configs → possibly mild overfitting.

### Next
- Stage 1c: 6 modules × 2 ranks × seeds {105-109} × **6 epochs** (48 new jobs + 2 old)
- Expected: 6-epoch delta ~+0.003, needs 10 seeds to evaluate

## 2026-10-05 — Cycle 1e (Stage 1a — dose-response)

### Results

**intermediate.dense (FFN) — monotone signal present:**

| Rank | seed 100 | seed 105 |
|---|---|---|
| 1 | 0.7956 | 0.7877 |
| 4 | 0.8022 | 0.8013 |
| 16 | 0.8078 | 0.8179 |
| 32 | 0.8129 | 0.8101 |

- Spearman rho = **+0.878**, p = 0.004
- Per-seed: {100: +1.0, 105: +0.8} — both seeds monotone
- Delta rank 32 vs rank 1: **+0.020**

**attention.self.key — chaotic:**

- rho = -0.293, p = 0.48
- Per-seed: {-0.4, -0.6} — not consistent
- → Rejected, noise

### Conclusions

- First time a monotone signal is found at any resolution.
- `intermediate.dense` (FFN) has a real capacity need.
- The hypothesis "capacity need does not exist" is rejected at the module-type level.

### Warning
- Only 2 seeds. Effect 0.020 > the initially estimated τ (0.0026). Could be luck.

### Next
- Stage 1b: 6-epoch test cho intermediate.dense (~1.5h)
- Stage 1c: 10 seeds module-type (~7h)

## 2026-10-04 — Cycle 1c (Power analysis)

**Observed std** of (rank32 - rank1) delta = 0.01195.

| Effect size | n=5 | n=10 | n=20 | n=30 | n=50 |
|---|---|---|---|---|---|
| 0.005 | 0.11 | 0.22 | 0.43 | 0.60 | 0.83 |
| 0.010 | 0.30 | 0.66 | 0.94 | 0.99 | 1.00 |
| 0.015 | 0.57 | 0.94 | 1.00 | 1.00 | — |
| 0.020 | 0.80 | 1.00 | 1.00 | — | — |

**Conclusions:**
- 5 seeds can only detect effects ≥ 0.020 (power ≥ 0.8)
- Observed effect: 0.005–0.010 → underpowered
- Need 20 seeds for an effect of 0.010, 50 seeds for an effect of 0.005

**Implication:** The current negative result is not conclusive. Need to run more seeds or an equivalence test with bound δ = 0.02.

**File:** `results/analysis/power_analysis.txt` (if the output is saved), `code/power_analysis.py`

## 2026-10-04 — Cycle 1b (Module-type pilot)

### Setup
- 6 module types × 2 ranks × 5 seeds = 60 runs
- Config: XLM-R base, batch 32, LR 2e-4, 3 epochs
- File: `results/pilot/results_type.csv`

### ICC results per module

| Module | ICC | rank1 | rank32 |
|---|---|---|---|
| intermediate.dense | **0.264** | -0.0067 | +0.0038 |
| attention.output.dense | 0.129 | -0.0027 | +0.0034 |
| output.dense | 0.111 | -0.0019 | +0.0037 |
| attention.self.key | 0.069 | +0.0042 | -0.0022 |
| attention.self.query | 0.061 | -0.0052 | +0.0010 |
| attention.self.value | 0.000 | -0.0053 | -0.0054 |

### ANOVA (attention vs FFN)
- Rank 1: F=0.192, p=0.665
- Rank 32: F=0.771, p=0.388

### Conclusions

NO-GO at all 3 resolutions:
- Single layer: ρ = 0.0
- Layer group: ICC = 0.03
- Module type: ICC max = 0.26

→ Capacity need cannot be measured at any resolution with 5 seeds.

**A weak signal does exist:**
- `intermediate.dense` (FFN): rank 32 better than rank 1 (+0.0105), ICC = 0.26
- `attention.self.value`: ICC = 0 — does not respond to rank at all
- Attention in general does not respond to rank

### Next
- Run power analysis to show the negative result is not due to lack of power
- Write an audit paper on the negative result with equivalence testing

## 2026-10-04 — Cycle 1b (Coarse-unit analysis)

### Coarse-unit analysis (3 layer groups: bottom/middle/top)

Run `code/analyze_coarse.py` on the existing pilot.

| Metric | Rank 1 | Rank 32 |
|---|---|---|
| ICC | 0.027 | 0.037 |
| ANOVA p | 0.633 | 0.559 |
| Group mean ΔF1 | -0.005 to +0.001 | -0.002 to +0.002 |

### Finding: seed effect dominates

Per-seed group mean ΔF1 shows:
- Seed 100: every group negative (-0.02)
- Seed 103: every group positive (+0.01)
- Other seeds: near 0

→ ΔF1 depends on the SEED, not on the LAYER/GROUP.

### Conclusions

At both single-layer AND layer-group levels, capacity need is NOT measurable. The ΔF1 profile is mostly seed noise.

### Next
- Run a module-type pilot (attention vs FFN) to check whether the signal exists at the module level
- If not → accept the negative result, write an "audit negative result" paper

## 2026-10-04 — Cycle 1 (Pilot C1 + G1 result)

### Pilot run
- 125/125 runs completed
- Time: ~7 hours (2× T4 in parallel)
- Cell: C1 (UIT-VSFC sentiment, VI)
- Config: XLM-R base, batch 32, LR 2e-4, 3 epochs
- File: `results/pilot/results_C1.csv`
- Baselines: `results/pilot/baseline/{lr_grid_b32,smoke_b32,smoke_b8}.csv`

### Baseline metrics

**Smoke test (1 epoch, LR 2e-4, seed 100):**

| GPU | Batch | F1 | Time |
|---|---|---|---|
| 0 | 32 | 0.6818 | 142s |
| 1 | 8 | 0.7750 | 155s |

**LR grid (batch 32, 4 epochs, seed 100):**

| LR | F1 | Time |
|---|---|---|
| **2e-4** | **0.8255** | 541s |
| 3e-4 | 0.7912 | 567s |
| 4e-4 | 0.8108 | 552s |

→ LR fixed at **2e-4**, batch 32.

### G1 analysis (single-layer resolution, 5 seeds)

| Metric | Rank 1 | Rank 32 |
|---|---|---|
| σ²_LR | 0.0 | 0.0 |
| ρ (reliability) | 0.0 | 0.0 |
| perm_p | 0.379 | 0.048 |
| split_half (median) | 0.14 | 0.49 |
| CI split-half | [-0.98, 0.75] | [-0.55, 0.81] |
| frac_layer > 2SE | 0% | 16.7% |

- σ²_ε (rank 1): 1.85e-4 → std ≈ 0.0136
- σ²_ε (rank 32): 1.37e-4 → std ≈ 0.0117
- Power H1 (if the estimate is real): **0.046**

### G1 decision

**NO-GO** at single-layer resolution.

**Reason:**
- No variance between layers (σ²_LR = 0)
- Reliability profile = 0
- Effect size (~0.006) < noise std (~0.013), SNR ≈ 0.46
- Power is insufficient (4.6%)

**Implications:**
1. Single-layer resolution is not sufficient to measure capacity need reliably.
2. Rank-allocation methods based on single-layer scoring (AdaLoRA, IGU-LoRA, BaRA) may be optimizing on a signal weaker than seed noise.
3. Move to coarse units: layer groups (bottom/middle/top) and module types (attention/FFN).
4. Need a power analysis before running the coarse-unit pilot.

### Next
- Update README: G1 = NO-GO
- Push GitHub
- Decision on direction A (analyze coarse on old data) / B (coarse pilot) / C (single-layer with many seeds)

---

## 2026-10-03 — Cycle 0 (Local setup + Kaggle setup)

### Local setup
- Setup repo `peft-rank-audit`
- Installed peft 0.21.2, transformers 5.16.1, torch 2.13.0+cpu
- Pytest: **9/9 pass**
- Prepare data UIT-VSFC: 12,780 / 1,598 / 1,599
- Class dist: [5986, 522, 6272]
- Near-dup leak: 3.5% val, 2.6% test
- Gate G0: N=1500 feasible cho ρ = 1/5/20

### Kaggle environment
- 2× Tesla T4 (16 GB each, 15.64 GB usable)
- torch CUDA, transformers 5.16.1, peft 0.21.2
- Removed `torchao 0.10.0` (conflicts with peft ≥ 0.16)
- Code cloned from GitHub: `lequangphat2006/Peft-Rank-Audit`
- Data mount: `/kaggle/input/datasets/lequangphat260206/peft-data`

### 2-GPU function
- Defined `run_2gpu()` in the notebook
- Each GPU runs its own subprocess, with `CUDA_VISIBLE_DEVICES` set
- Logs stream in parallel with tags `[GPU0]`, `[GPU1]`
- Merge the results from the 2 CSV files when done

### Problems encountered and fixes
- **torchao conflict:** `ImportError: Found incompatible version of torchao 0.10.0`. Fix: `pip uninstall -y torchao`.
- **Doubled `code/code/` path:** cloning the repo into `/kaggle/working/code` puts the code in `/kaggle/working/code/code/`.
- **Kaggle session reset:** `/kaggle/working/` is wiped when the session ends. Re-run Cells 1–5 in a new session.
- **README mojibake:** write the file with Python using `encoding='utf-8'` instead of Notepad.

## 2026-11-15 — Post-review completion (T2/T3, 1e-4 control, meta-analysis, docs)

### Added
- **T2 and T3 (post-hoc, not registered):** T2 re-run of the main protocol (seeds 300-315 / 200-215), T3-F2 and T3-F3 (alternative stratified folds, 4 seeds each); results under `results/ext/t2/` and `results/ext/t3/`. T2_XLM equals R1 on 80/80 runs, so E1 of B1X and T2 are not independent.
- **5e-5 PhoBERT extension** (`results/tuning/tuning_5e5.csv`, scored on test.csv; LR selection must use `cal_macro_f1`) and **9 same-session control runs at 1e-4** (`results/ext/phobert/tune_ctrl_1e4.csv`, calibration split). Table: `code/ext_lr_control_table.py` -> `results/ext/phobert/lr_control_table.json`. Calibration F1 1e-4 vs 5e-5: rank 8 0.7837 vs 0.7633, rank 16 0.7888 vs 0.7834, rank 32 0.7967 vs 0.7777; differences +0.0205 / +0.0053 / +0.0190 vs threshold 0.005. LR map unchanged (rank 16 only narrowly above threshold).
- Deviation recorded: B1X ran before the registered extension was applied (`extended: false`), and 5e-5 ran after B1X results were seen.

### Fixed
- `code/ext_fix_all.py` now reads deltas and SEs from the confirmatory*.json files (no hand-typed values), reports DerSimonian-Laird + t(k-1) and HKSJ intervals, tau, Q and I2, and prints the spec curve for B1X and T2. Output: `results/ext/meta_analysis.json` (pooled +0.0020; DL+t [-0.0095, +0.0135]; HKSJ [-0.0106, +0.0145]; tau 0.0059; Q p = 0.023).
- `code/ext_meta_analysis.py` uses t(k-1) quantiles instead of z = 1.96.
- `code/ext_lr_rule.py`: `resolve_f1_col` forces `cal_macro_f1` (or aborts) if any row was scored on a file other than calibration.csv.
- Tests added for both fixes (`code/test_ext_analysis.py`: 16 pass).
- Manuscript v3: overclaims removed (nullified, confirms zero, independent, proves, artifact, AdaLoRA mechanism, DeltaW saturation); Q p corrected to 0.023, pooled to +0.0020.
- `results/analysis/final_results.json` and `v1b_h3_fixed.json`: H3_fixed conclusion reworded (sign-reversed, not robust under the registered rule).
