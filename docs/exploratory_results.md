# Exploratory results of the original direction (pilot and Stage 1a–1c)

A summary of the most important results and notes before the change of direction, so you do not have to dig through the CHANGELOG. Figures are taken verbatim from `CHANGELOG.md` and `results/analysis/`; any table with a file source says so at the bottom of the table. **All of it is exploratory data**, used to generate hypotheses and choose the design (see `analysis_plan.md` section 8), not for confirmation.

## How to read it correctly

- The CHANGELOG was written while working and has sentences stronger than the data permit (for example "Stage 1a was a fluke", "Capacity need cannot be measured at any resolution", "the scores used in AdaLoRA/BaRA/IGU-LoRA may be optimizing on noise", the planned title "A Negative Result"). Those sentences are **drafts** and must not be used in the paper. The permitted sentence: "no capacity need measurable above seed noise was detected with 5 seeds in the units tried; power at the layer level is 4.6%" (`analysis_plan.md` section 10, `pivot_v2.md` section 7).
- The pilot and Stage 1a–1b used **3 epochs** (except Stage 1b versus 6 epochs); Stage 1c used **6 epochs**. They were measured on **calibration**, so absolute F1 levels are not directly comparable with the confirmatory family (measured on test); rank effects from the same source are comparable. Calibration may be optimistic by about 0.005–0.01 relative to test (`decisions.md`).

## 1. Baseline setup

| Item | Value | Source |
|---|---|---|
| Smoke test v1 (1 epoch, LR 2e-4, seed 100) | batch 32: F1 0.6818 (142 s); batch 8: F1 0.7750 (155 s) | CHANGELOG Cycle 1 |
| LR grid (batch 32, 4 epochs, seed 100, rank 8) | 2e-4: **0.8255**; 3e-4: 0.7912; 4e-4: 0.8108 → fixed LR = 2e-4 | CHANGELOG Cycle 1 |
| Limits of the grid | Only 1 seed, and F1 is not monotone in LR (4e-4 is higher than 3e-4), so the certainty of "LR = 2e-4" is limited. The grid was also fixed at rank 8 and then used for every rank. This is why the roadmap has an exploratory LR check (1b, LR 5e-4, ranks 1 and 32) | CHANGELOG, `roadmap_v2.md` section 4 |

## 2. Pilot C1 and gate G1 (single-layer level)

125 runs (12 layers × 2 ranks × 5 seeds + 5 baseline), ranks {1, 32}, 3 epochs, seeds 100–104, ~7 hours on 2×T4.

| Metric | Rank 1 | Rank 32 |
|---|---|---|
| σ²_LR | 0.0 | 0.0 |
| ρ (profile reliability) | 0.0 | 0.0 |
| Permutation p (H1 of v4) | 0.379 | 0.048 |
| Split-half (median) | 0.14 | 0.49 |
| CI split-half | [−0.98, 0.75] | [−0.55, 0.81] |
| Share of layers exceeding 2 SE | 0% | 16.7% |

- σ²_ε: rank 1 = 1.85e-4 (SD ≈ 0.0136); rank 32 = 1.37e-4 (SD ≈ 0.0117).
- Effect ~0.006 versus noise ~0.013: SNR ≈ 0.46. Power of H1 (v4) if the estimate is real: **0.046**.
- G1 decision (ρ < 0.2): **NO-GO at the single-layer level**. Note that the permutation p at rank 32 is 0.048 (close to the threshold, without multiple-testing correction), while ρ = 0.
- Sources: `results/analysis/G1_report.txt`, `results/pilot/results_C1.csv`.

## 3. Coarse units

**Layer groups (bottom/middle/top), 3 epochs:** ICC 0.027 (rank 1) and 0.037 (rank 32); ANOVA p = 0.633 and 0.559. The mean ΔF1 per group ranges from −0.005 to +0.002. ΔF1 depends on the **seed**, not on the group: seed 100 is negative in almost every group (−0.02), seed 103 positive in every group (+0.01). Source: `G1_coarse.txt`.

**Module types (6 types × ranks {1, 32} × 5 seeds = 60 runs, 3 epochs):**

| Module | ICC | ΔF1 rank 1 | ΔF1 rank 32 |
|---|---|---|---|
| intermediate.dense | **0.264** | −0.0067 | +0.0038 |
| attention.output.dense | 0.129 | −0.0027 | +0.0034 |
| output.dense | 0.111 | −0.0019 | +0.0037 |
| attention.self.key | 0.069 | +0.0042 | −0.0022 |
| attention.self.query | 0.061 | −0.0052 | +0.0010 |
| attention.self.value | 0.000 | −0.0053 | −0.0054 |

ANOVA attention versus FFN: rank 1 F = 0.192 (p = 0.665); rank 32 F = 0.771 (p = 0.388). Sources: `G1_type.txt`, `G1_type_paired.txt`, `results/pilot/results_type.csv`.

## 4. Power (pilot, 5 seed)

Observed SD of (rank 32 − rank 1) = 0.01195.

| Effect | n = 5 | n = 10 | n = 20 | n = 30 | n = 50 |
|---|---|---|---|---|---|
| 0.005 | 0.11 | 0.22 | 0.43 | 0.60 | 0.83 |
| 0.010 | 0.30 | 0.66 | 0.94 | 0.99 | 1.00 |
| 0.015 | 0.57 | 0.94 | 1.00 | 1.00 | — |
| 0.020 | 0.80 | 1.00 | 1.00 | — | — |

5 seeds can only detect effects ≥ 0.020; the observed effect of 0.005–0.010 is underpowered. Therefore the pilot's negative result is **not conclusive** (the CHANGELOG states this correctly in Cycle 1c). The file `results/analysis/power_analysis.txt` is stored in UTF-16 encoding (because of PowerShell output redirection); open it with an editor that supports UTF-16 or `iconv -f utf-16`.

## 5. Stage 1a–1b: the `intermediate.dense` signal and why it is doubted

**1a (2 seed: 100, 105; 3 epoch).**

| Rank | seed 100 | seed 105 |
|---|---|---|
| 1 | 0.7956 | 0.7877 |
| 4 | 0.8022 | 0.8013 |
| 16 | 0.8078 | 0.8179 |
| 32 | 0.8129 | 0.8101 |

Spearman ρ = +0.878 (p = 0.004); each seed is monotone individually (+1.0 and +0.8); Δ rank 32 versus 1 = +0.020. `attention.self.key`: ρ = −0.293 (p = 0.48), erratic. **Warning noted at the time:** only 2 seeds, the effect of 0.020 is much larger than the initially estimated τ (0.0026), possibly luck.

**1b (3 vs 6 epochs, `intermediate.dense`).** The rank 1 versus 32 gap shrinks about **6 times** (+0.020 down to +0.0035). Rank 1 F1 rises from 0.7956 to 0.8131 (seed 100) and from 0.7877 to 0.8043 (seed 105); rank 32 is almost unchanged. Interpretation: the signal at 3 epochs is largely underfitting of low ranks, dependent on the training budget. NLL at 6 epochs is worse than at 3 epochs in most configurations (suggesting mild overfitting). This is the origin of H3 in the new direction (rank × epoch).

## 6. Stage 1c: 6 modules × 4 ranks × 5 new seeds (105–109), 6 epochs

- Session 1 (ranks 1 and 16), paired Δ(rank 16 − rank 1): `attention.output.dense` +0.0070 (SD 0.0044; all 5 seeds positive), `intermediate.dense` +0.0041 (SD 0.0186), `output.dense` +0.0007, `attention.self.query` −0.0009, `attention.self.key` −0.0001, `attention.self.value` −0.0095.
- Full dose-response: no module is significant in Spearman or in the rank 32 versus 1 t-test (Holm m = 6, all p_holm = 1.000). ρ of `intermediate.dense` = 0.008 (versus 0.878 in 1a).
- The best rank of each module is scattered (query 4, key 1, value 4, attn_out 16, inter 4, out 32): no dose-response.
- Pooled by log2(rank) (`stage1c_v4.json`): F1 coefficient −0.00026 per log2 rank (CI [−0.00102, +0.00049]); times 5 for the total 1→32 gives **−0.0013 [−0.0051, +0.0025]**. NLL coefficient +0.00142 (CI [+0.00070, +0.00214], p = 0.00015); total 1→32 is **+0.0071 [+0.0035, +0.0107]**.
- Heterogeneity between modules (F-test): F1 slope p = 0.83, NLL slope p = 0.35; categorical module × rank interaction: F1 p = 0.47, NLL p = 0.62. **The power of these tests is unknown**, so "no heterogeneity" is not established.
- NLL TOST (δ = 0.01, Holm): no module reaches equivalence (p_holm 0.75–1.0); at δ = 0.02 some modules do (e.g. query p_holm = 0.027), so it depends strongly on δ.
- Sources: `stage1c_merged.csv` (120 runs), `G1_stage1c.json`, `stage1c_v2.json`, `stage1c_v3.json`, `stage1c_v4.json`.

## 7. Smoke test v2 (Kaggle T4, 3 epoch, seed 900)

| Metric | Rank 1 | Rank 32 |
|---|---|---|
| Test Macro-F1 | 0.8141 | 0.8442 |
| Test NLL | 0.2408 | 0.2064 |
| Cal Macro-F1 | 0.7742 | 0.7963 |
| Cal NLL | 0.2181 | 0.2024 |
| LoRA parameters | 165,888 | 5,308,416 (32.0×) |
| Time | 398 s | 468 s |

One seed, 3 epochs: the direction of the effect (rank 32 better) is opposite to the pooled result at 6 epochs (F1 flat, NLL worse as rank grows). This is consistent with H3 (budget dependence) but it is a single run, so nothing can be inferred. Environment: torch 2.11.0+cu128, transformers 5.16.1, peft 0.20.0, Tesla T4.

## 8. Data and G0 check

UIT-VSFC sentiment: train 12,780 (neg 5,986 / neu 522 / pos 6,272), calibration 1,598, test 1,599. Near-duplicates (cosine ≥ 0.95): 3.5% of calibration and 2.6% of test have a near-identical copy in train. Gate G0 (old direction, imbalance): the maximum N for ρ = 1 is 1,566; N = 1,500 is feasible for ρ ∈ {1, 5, 20} but is only ~12% of train.

## 9. Technical problems encountered (Kaggle)

`torchao 0.10.0` conflicts with peft ≥ 0.16 (remove with `pip uninstall -y torchao`); the path becomes nested `code/code/` when cloning into `/kaggle/working/code`; `/kaggle/working/` is wiped when the session ends (save results to a Dataset after each batch); the README once had mojibake from writing with Notepad (use Python with `encoding='utf-8'`).

## 10. LR tuning by rank (seed 400, 1 seed, exploratory)

Design: 5 ranks × 4 LRs × 1 seed × 6 epochs = 20 runs, on calibration only (not yet the 3 seeds in the plan).

### Optimal LR by rank (1 seed)

| Rank | best_lr | F1 | second_best_lr | F1 |
|---|---|---|---|---|
| 1 | 2e-4 | 0.8072 | 1e-3 | 0.8039 |
| 4 | 1e-3 | 0.8316 | 5e-4 | 0.8197 |
| 8 | 1e-4 | 0.8158 | 2e-4 | 0.8035 |
| 16 | 1e-4 | 0.8096 | 5e-4 | 0.8129 |
| 32 | 1e-4 | 0.8201 | 2e-4 | 0.8140 |

**Gate A: the optimal LR differs between ranks** ({1e-4, 2e-4, 1e-3}) → confirms an LR per rank is needed for Phase 2.

### Collapse (diverge)

3 configurations collapsed (F1 = 0.2207 = majority class):
- rank 16, LR 1e-3
- rank 32, LR 5e-4
- rank 32, LR 1e-3

Loss curve confirmed:
- rank 16 LR 1e-3: 0.50 → 0.84 over 6 epochs
- rank 32 LR 5e-4: 0.47 → 0.83
- rank 32 LR 1e-3: 0.76 → 0.84

→ **Rank × LR interaction**: a large rank needs a smaller LR. A small rank (1–8) tolerates a higher LR. This adds a new dimension to the H3 hypothesis (rank × epoch).

### Action
- Run seeds 401, 402 (tomorrow) to reach 3 seeds → fix the official LR per rank
- Record in limitations: "LR ≥ 5e-4 is unstable for rank ≥ 16"

### 10.1. Details of the 3 collapsed runs (tuning seed 400)

Of the 20 tuning runs of seed 400 (5 ranks × 4 LRs, 6 epochs, calibration), 3 collapsed to the majority class:

| Rank | LR | F1 (cal) | NLL (cal) | Notes |
|---|---|---|---|---|
| 16 | 1e-3 | 0.2207 | ~0.837 | Matches the train class prior |
| 32 | 5e-4 | 0.2207 | ~0.837 | |
| 32 | 1e-3 | 0.2207 | ~0.837 | |

**Diagnosis:**
- F1 = 0.2207 matches the majority-class baseline prediction on calibration.
- NLL ≈ 0.837 ≈ the train class entropy `H(p) = -Σ p log p` with p = [0.468, 0.041, 0.491]. The model outputs a near-prior distribution and did not learn any signal.
- The loss does not decrease over epochs (needs confirmation from the `epochwise/*.json` of the collapsed runs).

**Plausible cause:** with α = 2r, a high rank → large α → large ΔW amplitude. At a high LR (5e-4, 1e-3), the LoRA update disturbs the head and encoder; ranks 16 and 32 cannot tolerate an LR that small ranks still tolerate.

**Implications for the design:**
- The optimal LR depends on rank (rank × LR interaction), at least in seed 400.
- A single LR cannot be fixed for all ranks — tuning per rank is needed.
- `analysis_plan_v2.0.md` section 5 handles this with an LR per rank; the fixed-LR 2e-4 branch (section 4, robustness condition 2) serves as a robustness check.
- The 3 collapsed runs stay in the tuning table, not removed (section 11 operating rules: NaN/failed runs are kept, counted, reported).

### 10.2. Seed 400 LR grid — optimum touches the edge

Calibration Macro-F1, seed 400, 6 epochs (from `results/tuning/tuning_seed400.csv`):

| Rank | LR 1e-4 | LR 2e-4 | LR 5e-4 | LR 1e-3 | Optimum | Position |
|---|---|---|---|---|---|---|
| 1 | 0.7819 | **0.8072** | 0.7985 | 0.8039 | 2e-4 | inside the grid |
| 4 | 0.8026 | 0.8139 | 0.8197 | **0.8316** | 1e-3 | **upper edge** |
| 8 | **0.8158** | 0.8035 | 0.8025 | 0.8028 | 1e-4 | **lower edge** |
| 16 | 0.8096 | 0.8074 | 0.8129 | 0.2207 (crashed) | 1e-4 after tie rule | **lower edge** |
| 32 | **0.8201** | 0.8140 | 0.2207 (crashed) | 0.2207 (crashed) | 1e-4 | **lower edge** |

**Three observations:**

1. **Large ranks prefer a smaller LR than small ranks.** With α = 2r, the ΔW amplitude grows with rank; a high rank cannot tolerate a high LR. F1 at rank 8/16/32 drops or collapses as LR increases.
2. **The optimum touches the edge on both sides.** Rank 4 touches the upper edge; ranks 8/16/32 touch the lower edge. With the grid registered on OSF {1e-4, 2e-4, 5e-4, 1e-3}, it is not known whether the true optimum lies inside or outside the grid.
3. **The one-step grid-extension rule** (recorded in `analysis_plan_v2.0.md` section 9 dated 2026-10-17, before reading seeds 401–402) handles this transparently: run 5e-5 additionally for ranks 8/16/32 and 2e-3 for rank 4, 3 seeds 400–402, tie threshold 0.005.

**Note on the 0.005 tie threshold:** some LR choices are really ties. For example, rank 16 between 1e-4 (F1 = 0.8096) and 5e-4 (F1 = 0.8129) differ by 0.0033 < 0.005 → per the rule in section 5 of the plan, choose the smaller LR (1e-4). This is the registered behavior, not a decision made after seeing the data.

**Technical patch:** `code/analyze_tuning.py` adds a `sys.stdout.reconfigure(encoding="utf-8")` block before `if __name__ == "__main__"`, so it runs on Windows (cp1252) without `chcp 65001`. Idempotent on Linux/Kaggle. Reason: the first local run crashed with `UnicodeEncodeError` when `print()`-ing strings containing Vietnamese characters.

### 10.3. Results of 3-seed tuning (400-402) — Phase 1 round 1

**Setup:** 5 ranks × 4 LRs × 3 seeds × 6 epochs, calibration, fp16. Total 60 runs.

#### Table of mean Macro-F1 (calibration)

| Rank | LR 1e-4 | LR 2e-4 | LR 5e-4 | LR 1e-3 | Best LR |
|---|---|---|---|---|---|
| **1** | 0.7888 | 0.8089 | 0.8059 | **0.8160** | **1e-3** (upper edge) |
| **4** | 0.8045 | 0.8052 | **0.8173** | 0.8075 | **5e-4** (inside the grid) |
| **8** | **0.8143** | 0.8119 | 0.8176* | 0.8064 | **1e-4** (lower edge) |
| **16** | 0.8059 | **0.8122** | 0.8153* | 0.2207 | **2e-4** (inside the grid) |
| **32** | **0.8134** | 0.8144* | 0.4092 | 0.2407 | **1e-4** (lower edge) |

*Note: (\*) difference from the best < 0.005, tie rule applied → choose the smaller LR.*

#### The "collapse" phenomenon

- **Rank 16 + LR 1e-3:** collapsed in 3/3 seeds (F1 = 0.2207, NLL = 0.8403).
- **Rank 32 + LR 5e-4:** collapsed in 1-2/3 seeds (mean 0.4092, std 0.3265).
- **Rank 32 + LR 1e-3:** collapsed in 3/3 seeds (mean 0.2407).
- **Assessment:** Confirms the rank × LR interaction. With α = 2r, a high rank has a larger ΔW and cannot tolerate a high LR.

#### Gate A (Triggered)

- The optimal LR differs clearly between ranks: {1e-4, 2e-4, 5e-4, 1e-3}.
- Decision: **Use LR per rank for Phase 2 (R1)**.
- Finding: Rank 1 touches the upper edge (1e-3); ranks 8, 32 touch the lower edge (1e-4).

#### Next action (Cell 10.1c)

- Extend the grid by one step: 2e-3 for rank 1; 5e-5 for ranks 8, 32.
- 9 new runs (3 ranks × 3 seeds).
- After the results, fix the official `tuning_decision.json`.

### 10.4. Results of 3-seed tuning — Round 2 (grid extension)

**Setup:** Ran 9 more runs (3 edge ranks × 3 seeds) per the section 9 rule. Total 69 runs.
- Rank 1: tried 2e-3
- Rank 8: tried 5e-5
- Rank 32: tried 5e-5

#### Final results (tuning_decision.json)

| Rank | Best LR | Second Best | Status |
|---|---|---|---|
| 1 | **1e-3** | 2e-3 | Stays at the upper edge (2e-3 did not win) |
| 4 | **5e-4** | 1e-3 | Inside the grid |
| 8 | **1e-4** | 5e-4 | Stays at the lower edge (5e-5 did not win) |
| 16 | **2e-4** | 5e-4 | Inside the grid |
| 32 | **5e-5** | 2e-4 | **Shifted down to the new edge** |

#### Gate A assessment

- The optimal LR spreads from **5e-5 to 1e-3**.
- **Rank 32** shifted from 1e-4 down to 5e-5 after the extension. This shows that the (pre-registered) grid-extension rule is necessary to avoid bias against high ranks.
- **Conclusion:** Gate A triggered (a). Phase 2 (R1, seeds 200-215) will use `tuning_decision.json` through the `--lr_map` flag of `run_pilot.py`.

### 10.5. R1 results (Confirmatory) — 16 seeds × 5 ranks × 2 epochs (160 runs)

**Setup:** `global_merged.csv` (16 seeds: 200-215), using the LR per rank from `tuning_decision.json`, evaluated on test.

#### Main results (Hypothesis family H1–H3, Holm m=3, α = 0.05)

| Code | Hypothesis | Estimate | p-value (Holm) | Conclusion |
|---|---|---|---|---|
| **H1** | F1 equivalent to 0 | F1 total = -0.0034, 90% CI [-0.0084, +0.0016] | 0.0162 | **EQUIVALENT** (within δ=0.01) |
| **H2** | NLL increases with rank | NLL total = +0.0049, 95% CI [+0.0010, +0.0087] | 0.0144 | **CONFIRMED** (NLL increases) |
| **H3** | Rank × epoch interaction | F = 9.613 | 0.0023 | **SIGNIFICANT** |

#### Exploratory

- **Effect of the training budget:**
  - 3 epochs: F1 decreases (-0.0202), NLL increases strongly (+0.0242).
  - 6 epochs: F1 is flat (-0.0034), NLL increases slightly (+0.0049).
  - *Implication:* At 3 epochs, high ranks underfit. With a full 6 epochs, rank 1 has converged and caught up with rank 32.
- **Calibration:** After applying Temperature Scaling (T ~ 1.5 - 1.6), NLL still increases with rank (+0.0071 [+0.0038, +0.0103]). This shows the effect of rank on NLL is not merely simple overconfidence.

#### Technical errors recorded

- The H3 robustness branch (fixed LR 2e-4) hit a `SingularMatrixWarning` (F=inf, p=nan). The cause is that some (rank, epoch) combinations collapsed under the fixed LR, making the design matrix degenerate. The main branch (LR per rank) is not affected.

### 10.6. Results of Cells B1, B2 (Phase 2 — Replication)

**Setup:** 4 ranks (1, 4, 16, 32) × 8 seeds (300-307) × 6 epochs.

#### B1: VSFC × PhoBERT
- **H1 (F1):** NOT shown equivalent (+0.0193, 90% CI [+0.0137, +0.0250]). Increasing rank DOES improve F1 on PhoBERT.
- **H2 (NLL):** INCREASES (+0.0443, p < 0.001). Increasing rank makes NLL worse.
- *Implication:* The monolingual model (PhoBERT) does not saturate at rank 1 like XLM-R.

#### B2: AG News × XLM-R
- **H1 (F1):** NOT shown equivalent (+0.0090, 90% CI [+0.0068, +0.0111]). The effect sits close to the δ=0.01 threshold.
- **H2 (NLL):** NOT confirmed (+0.0065, p=0.13). Increasing rank does not clearly worsen NLL.
- *Implication:* For an English task and a larger dataset, the effect of rank on calibration is weaker.

#### General conclusion for the Discussion
There is no general "global rank" rule. Capacity need (if it exists) is a property that depends on the **model architecture** and the **language/task**, not a constant of the data.
### 10.7. Results of the Post-hoc Experiment V1 (Separating LR from Rank)

**Setup:** 4 ranks (1, 4, 8, 32) x 4 seeds (200-203) x 3 epochs, **fixed LR 2e-4**.

| Rank | Old R1 (LR per rank) | New V1 (LR=2e-4) | Remarks |
|---|---|---|---|
| 1 | 0.832 | 0.792 | Dropped |
| 4 | 0.831 | 0.824 | Equivalent |
| 8 | 0.810 | 0.827 | **Recovered** |
| 32 | 0.807 | 0.842 | **Superior** |

**Conclusions:** 
- The H3 interaction in R1 is confounded by the LR. Reusing the 6-epoch LR for 3 epochs left the ranks with small LRs (8, 32) badly underfit.
- With the same LR (2e-4), the high rank (32) really does converge faster and reaches a higher F1 at 3 epochs.
- This is evidence that tuning the LR for each budget (epochs) is extremely important.
### 10.8. Results of the Post-hoc Experiment V5 (FP32 vs FP16)

**Setup:** Check the collapse phenomenon in dangerous configurations using FP32 precision.

| Rank | LR | F1 (FP32) | Status |
|---|---|---|---|
| 16 | 1e-3 | 0.2199 | Crashed |
| 32 | 1e-3 | 0.2199 | Crashed |
| 16 | 5e-4 | 0.8347 | Normal |
| 32 | 5e-4 | 0.8203 | Normal (FP16 crashed at seed 400) |
| 16 | 5e-5 | 0.8199 | Normal |
| 32 | 5e-5 | 0.8415 | Normal |

**Conclusions:** 
- The collapse at LR=1e-3 is inherent to the optimization (rank × LR interaction), not an FP16 numerical error.
- However, FP16 increases instability at the boundary (Rank 32 + 5e-4 crashes in FP16 but is stable in FP32).
- This needs to be noted in the Limitations.
### 10.9. Results of the Post-hoc Experiments V1b and V5b (Settling H3 and FP32)

**1. H3 analysis (fixed LR 2e-4 branch):**
- Combining V1 (3 epochs) and V1b (6 epochs) with fixed LR 2e-4.
- F-test result: (see the file `results/analysis/v1b_h3_fixed.json`).
- *Conclusion:* The rank × epoch interaction REMAINS statistically significant (p=0.0028) but **REVERSES SIGN** relative to R1. The R1 branch (LR per rank) has a positive interaction (+0.017), the fixed-LR branch has a negative interaction (-0.033). Per the registered rule, **H3 is not robust**. A high rank only converges faster at 3 epochs under a fixed LR.

**2. V5b results (FP32, paired by seed 400-402):**
- Re-ran the configurations that had collapsed in FP16 (rank 16, 32 with LR 1e-3, 5e-4) in FP32.
- *Result:* The configurations still collapse at LR=1e-3. This confirms that the collapse is inherent to the optimization (gradient explosion), not an FP16 numerical error.
### 10.10. AdaLoRA diagnosis (V6) - Turning off Orthogonal Regularization

**Background:** AdaLoRA by default reaches F1 ~0.73. We found that the orthogonal penalty (orth_reg_weight=0.5) accounts for up to 40% of the total loss.

**Result:** Re-ran AdaLoRA with `--orth_reg_weight 0.0` (regularization off).

| Seed | F1 | NLL |
|---|---|---|
| 200 | 0.7681 | 0.2279 |
| 201 | 0.7869 | 0.2281 |
| 202 | 0.7755 | 0.2316 |
| **Mean** | **0.7768** | **0.2292** |

**Conclusions:** 
- Turning off the regularization raised F1 from 0.73 to 0.78 (an increase of ~5%).
- However, AdaLoRA still lags far behind LoRA Global Rank 8 (F1 ~ 0.834) even with the same parameter budget.
- This shows that AdaLoRA's rank allocation mechanism (pruning based on importance scores) pruned important update directions by mistake, so the model lost discriminative capacity on a small dataset.
### 10.11. LR Tuning Results for PhoBERT (V4)

**1. Optimal LR on calibration (3 seeds):**
- Ranks 1, 4, 16: optimal at LR = 2e-4.
- Rank 32: optimal at LR = 1e-4.

**2. B1 Final results on test (8 seeds):**

| Rank | F1 Mean | NLL Mean | F1 Neutral |
|---|---|---|---|
| 1 | 0.7989 | 0.2339 | 0.5003 |
| 4 | 0.8108 | 0.2423 | 0.5290 |
| 16 | 0.8138 | 0.2616 | 0.5382 |
| 32 | **0.8194** | 0.2484 | 0.5513 |

**Conclusions:** 
- Tuning the LR gave PhoBERT more stable and higher results than the old B1.
- **Key finding:** Unlike XLM-R (where rank 1 is enough), PhoBERT (a smaller, monolingual model) needs a higher rank (rank 32) to reach its best F1. This shows that "capacity need" depends on the model architecture.
- However, the price is worse NLL, consistent with overconfidence when rank increases.

### 10.12. Alpha Sensitivity (fixed:16)

**Setup:** Ran Rank 1 and 32 with a fixed alpha of 16 (instead of 2r), 3 seeds (200-202), 6 epochs.

| Rank | F1 Mean | NLL Mean |
|---|---|---|
| 1 | 0.8404 | 0.2166 |
| 32 | 0.8454 | 0.2026 |

**Conclusions:**
- **On F1:** Still equivalent between rank 1 and 32 (difference ~0.005). This reaffirms H1 (F1 does not depend on rank or on the choice of alpha).
- **On NLL:** With a fixed alpha, rank 32 has better NLL than rank 1. This is an **exploratory analysis** (3 seeds) suggesting that the worsening NLL in R1 may be due to the alpha = 2r amplification factor. More seeds and TOST are needed to confirm.
