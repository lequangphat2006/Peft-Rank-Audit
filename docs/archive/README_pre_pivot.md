> **ARCHIVED — the README before the change of direction (2026-10-15).** The verbatim README as of 2026-10-04. Some parts of this file are wrong relative to the current code (the loss is stated as class-weighted, the pilot command says 6 epochs while the pilot ran 3); they are kept unchanged here and have been fixed in `README.md`.

<div align="center">

# PEFT Rank Audit

**Auditing the foundational assumption of rank allocation in PEFT**

*Can the capacity need of a module be measured, is it stable, and does it transfer?*

</div>

---

## Introduction

Adaptive rank allocation methods (**AdaLoRA**, **IGU-LoRA**, **BaRA**, **StatLoRA**) rest on a foundational assumption: **a module's uncertainty is a proxy for that module's capacity need**. This project tests that assumption systematically.

**Three contributions:**

1. A formal definition of *capacity need*, measured with a rank sweep.
2. Empirical validation of proxies, comparing uncertainty vs effective rank vs intrinsic dimension.
3. A theory of operating conditions — when a proxy is reasonable, when the parameter budget matters more than the allocation.

**Positioning:** No new algorithm is proposed. The value lies in measurement and audit.

---

## Status

| Phase | Status | Date |
|---|---|---|
| Code written | ✅ | 2026-10-03 |
| Pytest 9/9 pass | ✅ | 2026-10-03 |
| Data prepared | ✅ | 2026-10-03 |
| Push GitHub | ✅ | 2026-10-03 |
| Kaggle setup | ✅ | 2026-10-03 |
| Smoke test | ✅ | 2026-10-03 |
| LR grid | ✅ | 2026-10-03 |
| Pilot C1 (125 runs) | ✅ | 2026-10-04 |
| G1 analysis | ✅ NO-GO | 2026-10-04 |
| Main run | ⏳ | — |
| Manuscript | ⏳ | — |

---

## Research questions

| Code | Question | Hypothesis |
|---|---|---|
| RQ1a / H1 | Can capacity need be measured above seed noise? | Layer × rank interaction variance > 0 |
| RQ1b / H2 | Is the profile stable across seeds? | Split-half reliability ≥ threshold |
| RQ1c / H3 | Are the effects of layers additive? | Actual F1 ≈ additive F1 |
| RQ1d / H4 | Does the profile transfer across tasks/languages? | Kendall τb ≥ 50% of the reliability ceiling |
| RQ2a / H5 | Which proxy predicts the profile? | τb > 0.3 for at least 1 proxy |
| RQ2b / H6 | Does class imbalance reduce the value of the proxy? | τb decreases as ρ increases |
| RQ3 / H7 | Does oracle/proxy-based allocation beat the baseline? | Paired Wilcoxon, TOST |

---

## Repo structure

```
peft-rank-audit/
├── code/                    Source code
│   ├── rankcap.py           Rank allocation + LoRA patterns
│   ├── run_pilot.py         Training loop + sweep
│   ├── analyze_pilot.py     Statistical analysis + G1
│   ├── prepare_vsfc.py      Data preparation
│   └── test_rankcap.py      9 unit test
├── data/                    Data (not pushed)
│   ├── raw/                 3 original CSVs
│   └── vsfc_sent/           Prepared CSVs
├── notebooks/               Notebook Kaggle
├── results/                 Results from Kaggle
│   ├── pilot/               results_C1_*.csv
│   └── analysis/            G1 report, figures
├── scripts/                 Automation scripts
├── docs/                    Workflow + decisions
├── README.md                (this file)
└── CHANGELOG.md             Detailed log
```

---

## Data

**UIT-VSFC sentiment** — Vietnamese Students' Feedback Corpus

| Split | Samples | Role |
|---|---|---|
| Train | 12,780 | Training |
| Calibration | 1,598 | Choose LR, Temperature Scaling |
| Test | 1,599 | Final evaluation |

**Class distribution (train):**

| Label | Meaning | Samples | Share |
|---|---|---|---|
| 0 | Negative | 5,986 | 46.8% |
| 1 | Neutral | 522 | **4.1%** |
| 2 | Positive | 6,272 | 49.1% |

**Imbalance handling:** Class-weighted Cross-Entropy. No resampling.

**Near-duplicate leakage (cosine ≥ 0.95):**

- 3.5% of val has a near-duplicate in train
- 2.6% of test has a near-duplicate in train

**Gate G0:** N = 1500 is feasible for ρ ∈ {1, 5, 20}.

Data is not pushed to GitHub. Upload to the Kaggle Dataset `peft-data`.

---

## Environment

| Role | Platform | Configuration |
|---|---|---|
| Code + analyze | Local | Windows, RTX 3050 4GB, torch CPU-only |
| Train | Kaggle | T4 16GB, torch CUDA |

**Main libraries:** torch ≥ 2.1, transformers ≥ 4.45, peft ≥ 0.12, scikit-learn, scipy, statsmodels, pandas.

Install:

```bash
pip install -r requirements.txt
```

---

## How to run

### Local — prepare the data

```bash
python code/prepare_vsfc.py \
  --train data/raw/train.csv \
  --val   data/raw/val.csv \
  --test  data/raw/test.csv \
  --out_dir data/vsfc_sent \
  --text_col text --label_col label
```

### Local — run the tests

```bash
python -m pytest code/test_rankcap.py -v
```

### Kaggle — clone code

```bash
git clone https://github.com/lequangphat2006/Peft-Rank-Audit.git /kaggle/working/code
```

### Kaggle — train pilot

```bash
cd /kaggle/working/code
python run_pilot.py \
  --data_dir /kaggle/working/data/vsfc_sent \
  --model FacebookAI/xlm-roberta-base \
  --cell C1 \
  --sweep \
  --seeds 100 101 102 103 104 \
  --ranks 1 32 \
  --epochs 6 \
  --lr 2e-4 \
  --batch_size 32 \
  --max_len 128 \
  --eval_file calibration.csv \
  --out /kaggle/working/results_C1.csv
```

### Local — analyze the results

```bash
python code/analyze_pilot.py results/pilot/results_C1_merged.csv --cell C1
```

---

## Run log

| Cycle | Date | Session | Result | Notes |
|---|---|---|---|---|
| 0 | 2026-10-03 | Local setup | 9/9 pytest pass | peft 0.21.2 |
| 0 | 2026-10-03 | Push GitHub | commit 495f06d | 18 files |
| 0 | 2026-10-03 | Kaggle setup | Dataset mounted | 2× T4 16GB |
| 1 | 2026-10-03 | Smoke test | batch 8: 0.775, batch 32: 0.682 | 1 epoch |
| 1 | 2026-10-03 | LR grid | best LR = 2e-4 (F1 0.8255) | 4 epochs |
| 1 | 2026-10-04 | Pilot + G1 | ✅ 125/125, ρ=0.0 | NO-GO single-layer |

Details: see [CHANGELOG.md](CHANGELOG.md).

---

## Design decisions

Details: [docs/decisions.md](docs/decisions.md).

| Item | Value |
|---|---|
| Base model | `FacebookAI/xlm-roberta-base` |
| Num labels | 3 |
| Max length | 128 |
| LoRA base rank | 8 |
| LoRA alpha | 2r (`alpha_pattern`) |
| Target modules | 6/layer (Q/K/V/O/FFN) |
| Total modules | 72 |
| Batch size | 32 (T4) |
| Epochs | 6 (fixed) |
| LR | 2e-4 (fixed after the grid) |
| Warmup | 10% |
| Weight decay | 0.01 |
| Clip grad | 1.0 |
| Precision | bf16 |
| Seeds pilot | 100–104 |
| Ranks pilot | {1, 32} |

---

## Limitations

- Encoder-based only, text classification only, two languages (Vietnamese and English).
- Capacity need is conditional on context (other layers at rank 8).
- Only 12 layers → the per-cell ranking test has low power.
- Class imbalance is manipulated geometrically at small N (12% of train).
- Seed noise does not include variation from choosing the training set (fixed split).

---

## References

- Hu et al. (2022) — LoRA. ICLR.
- Zhang et al. (2023) — AdaLoRA. ICLR.
- Aghajanyan et al. (2021) — Intrinsic dimensionality. ACL.
- Nguyen & Nguyen (2020) — PhoBERT. EMNLP Findings.
- Conneau et al. (2020) — XLM-R. ACL.

---

## Contact

- **Corresponding author:** Dr. Đinh Thị Hồng Huyên
- **Co-author:** Lê Quang Phát
- **Affiliation:** Faculty of Information Technology, Quy Nhon University

<div align="center">
<sub>Last updated: 2026-10-04 · Status: G1 NO-GO, switch to coarse units</sub>
</div>
