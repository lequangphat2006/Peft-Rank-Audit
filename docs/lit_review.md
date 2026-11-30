# Literature review (lit review)

Updated: 2026-10-16. Reading status of each item: ✅ read carefully, ⏳ skimmed, ⬜ not yet read.
Update right before submission; once a journal is chosen, re-check against the journal's scope.

## 0. Positioning this paper in one sentence

"Recent studies show that conclusions about LoRA depend strongly on the learning rate; this paper
provides a pre-registered audit of the effect of global LoRA rank on Macro-F1 and NLL/ECE, when the
LR is tuned fairly for each rank, on XLM-R-base with Vietnamese, under two training
budgets, using TOST and 16 seeds."

## 1. LoRA and rank-adaptive variants (the objects being audited)

| # | Reference | Status | Role in the paper |
|---|---|---|---|
| 1 | Hu et al. 2022. LoRA: Low-Rank Adaptation of Large Language Models. ICLR. | ✅ | Defines LoRA, the BA notation, α/r |
| 2 | Zhang et al. 2023. AdaLoRA: Adaptive Budget Allocation for PEFT. ICLR. | ⏳ | Object: the assumption that "importance" can be measured per module |
| 3 | Kalajdzievski 2023. A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA (rsLoRA). arXiv:2312.03732. | ⏳ | α sensitivity at level C |
| 4 | IGU-LoRA (2024). Information-Geometric... | ⬜ | Object (needs verification) |
| 5 | BaRA (2024). Bayesian Rank Allocation... | ⬜ | Object (needs verification) |
| 6 | StatLoRA (2024/2025). Statistical... | ⬜ | Object (needs verification) |
| 7 | Unified Study of LoRA Variants. arXiv 2601.22708 (number needs verification) | ⬜ | Context for "conclusions depend on LR" |
| 8 | Parameter Efficient Instruction Tuning: An Empirical Study. arXiv 2411.16775. | ⏳ | Empirical context |
| 9 | Biderman et al. 2024. LoRA Learns Less and Forgets Less. TMLR. | ⏳ | Context for the "LR/rank confound" |
| 10 | Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning (2026). | ⬜ | Closest context; must be read before submission |
| 11 | Dettmers et al. 2023. QLoRA. NeurIPS. | ✅ | Context |
| 12 | Aghajanyan et al. 2021. Intrinsic Dimensionality Explains the Effectiveness of LM Fine-Tuning. ACL. | ✅ | Theoretical basis (low capacity) |

## 2. Calibration

| # | Reference | Status | Role |
|---|---|---|---|
| 13 | Guo et al. 2017. On Calibration of Modern Neural Networks. ICML. | ✅ | Temperature scaling, ECE |
| 14 | Ovadia et al. 2019. Can You Trust Your Model's Uncertainty? NeurIPS. | ⏳ | Robustness of calibration under distribution shift |
| 15 | Ovadia et al. (same) — used as the OOD framework | ⏳ | Motivation for Phase 6 (OOD) |
| 16 | (to be added) a recent paper on PEFT calibration (2024–2025) | ⬜ | Review when choosing the journal |
| 17 | Lakens 2017. Equivalence Tests: A Practical Primer. SPPS. | ✅ | TOST foundation |
| 18 | Schuirmann 1987. A comparison of the two one-sided tests procedure... | ✅ | Original TOST foundation |

## 3. Methodology (pre-registration, equivalence testing)

| # | Reference | Status | Role |
|---|---|---|---|
| 19 | Nosek et al. 2018. The preregistration revolution. PNAS. | ✅ | Motivation for pre-registration |
| 20 | Simmons et al. 2011. False-Positive Psychology. Psych. Science. | ✅ | Motivation (p-hacking, garden of forking paths) |
| 21 | Gelman & Loken 2014. The Statistical Crisis in Science. | ✅ | Same purpose |
| 22 | Hartung & Knapp 2001. On tests of the overall treatment effect in meta-analysis. | ⏳ | Meta-pooling (level C) |

## 4. Vietnamese and data

| # | Reference | Status | Role |
|---|---|---|---|
| 23 | Nguyen et al. 2018. UIT-VSFC: Vietnamese Students' Feedback Corpus. KSE. | ✅ | R1 |
| 24 | Ho et al. 2020. UIT-VSMEC: Vietnamese Social Media Emotion Corpus. LREC. | ⏳ | B2/B3 |
| 25 | Nguyen et al. 2023. ViSoBERT: A Pre-trained Language Model for Vietnamese Social Media. EMNLP. | ⏳ | B1/B3 |
| 26 | Nguyen & Nguyen 2020. PhoBERT. EMNLP Findings. | ✅ | B1 |
| 27 | Conneau et al. 2020. Unsupervised Cross-lingual Representation Learning at Scale (XLM-R). ACL. | ✅ | Base model |
| 28 | Liu et al. 2019. RoBERTa. arXiv:1907.11692. | ✅ | B5 |

## 5. English tasks

| # | Reference | Status | Role |
|---|---|---|---|
| 29 | Zhang et al. 2015. Character-level Convolutional Networks (AG News). | ✅ | B4 |
| 30 | Socher et al. 2013. Recursive Deep Models (SST-2). EMNLP. | ⏳ | B4 option 2 |

## 6. Gaps this paper fills

1. **Calibration under a rank sweep** — most papers on rank-adaptive LoRA only report
   accuracy/F1; NLL and ECE are almost absent. This paper reports both before and after temperature scaling.
2. **LR tuned per rank** — most compare ranks under one fixed LR, which biases against low ranks.
   This paper tunes the LR separately for each rank (5 ranks × 4 LRs × 3 seeds on calibration).
3. **Budget as a main variable** — 3, 6, 10 epochs and 20%/50% data; H3 (rank × epoch interaction)
   and the two LR branches (per-rank vs fixed) serve as robustness checks.
4. **Pre-registration + TOST + 16 seeds** — rare in the PEFT literature, which usually uses 3–5 seeds
   and only NHST.
5. **Small encoder, Vietnamese, little data** — adds a data point to a literature focused
   on English LLMs.

## 7. Open reading items (before submission)

- [ ] Verify the arXiv number of "A Unified Study of LoRA Variants" and the 2026 LR paper.
- [ ] Find 1–2 papers from 2024–2025 on PEFT calibration for comparison.
- [ ] Read IGU-LoRA, BaRA, StatLoRA to pin down exactly which "importance score" is being audited.
- [ ] Re-check against the journal's scope once chosen (11-06).

## 6. Update 2026-10-17 — Verification and additions

### 6.1. Learning Rate Matters — VERIFIED (important)

- **Lee, Y.-A., Ko, C.-Y., Chen, P.-Y., Yeh, M.-Y. (2026).** *Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning.* arXiv:2602.04998. ICML 2026 submission.
- When the LR is tuned fairly, 5 LoRA variants reach equivalent peak performance (within 1–2%); differences in optimal LR correlate with the largest Hessian eigenvalue.
- **Relevance to the project:** Gate A (the optimal LR shifts with rank) is the phenomenon the paper calls "different LoRA methods favor distinct LR ranges". Seed 400 confirms this in the global-rank setting (rank 4 → 1e-3, rank 8/16/32 → 1e-4). Can be cited as the closest context.

### 6.2. IGU-LoRA — VERIFIED

- **IGU-LoRA (ICLR 2026).** *Adaptive Rank Allocation via Integrated Gradients and Uncertainty-Aware Scoring.* OpenReview: MnToYQx9My.
- Replaces the instantaneous gradient (AdaLoRA) with **integrated gradients** in parameter space; adds EMA smoothing + an SNR-style uncertainty-aware score. More stable, outperforms LoRA/AdaLoRA/DoRA at the same budget.
- **Relevance to the project:** IGU-LoRA still uses a **score per component** (singular value direction) — the same "importance is measurable" assumption that this project audits. It is one of the 3 main audited methods (together with AdaLoRA, StatLoRA).

### 6.3. StatLoRA — VERIFIED

- **Gao, Y., Tan, V. Y. F. (2026).** *Statistical Inference for Rank Allocation in Low-Rank Adaptation.* arXiv:2607.20205. NUS.
- Formulates rank allocation as **statistical hypothesis testing**: each component has a test statistic + p-value → retain/prune under a prescribed rank budget.
- Benchmarks: DeBERTaV3-base, BART-Large, Qwen2.5-7B. Competitive with or better than vanilla LoRA, AdaLoRA, IGU-LoRA.
- **Relevance to the project:** StatLoRA is the newest method in the "importance-score-based rank allocation" group — a main object of the audit.

### 6.4. BaRA — VERIFIED

- **Duan, Z. et al. (2026).** *BaRA: Bayesian Adaptive Rank Allocation for Parameter-Efficient Fine-Tuning.* arXiv:2606.29184. Xidian University.
- Bayesian framework: sparse, context-dependent subset of latent factors; instance-wise effective rank variation. The generalization gap is controlled by the joint effective rank, not the max rank.
- Improves **uncertainty calibration** — directly related to the project's H2 (NLL).
- **Relevance to the project:** BaRA is the only adaptive rank allocation method with a calibration analysis → an important comparison object for H2.

### 6.5. Rethinking the Rank Threshold for LoRA Fine-Tuning — NEW, highly relevant

- **arXiv:2605.03724 (2026).** *Rethinking the Rank Threshold for LoRA Fine-Tuning.*
- **Rank-one sufficiency:** varying 5 axes orthogonally (train size, layer choice, architecture, scale, num classes), rank r=1 is not dominated by any other rank.
- On RoBERTa-base SST-2: the rank pattern is qualitatively unchanged when varying train size and layer index. Architecture affects absolute accuracy but does not change the direction of the rank trend.
- **Relevance to the project:** This paper is the closest to our direction — it measures the rank threshold along multiple axes of variation and finds rank-one sufficiency. Our result (F1 flat in rank) complements this observation in an XLM-R + Vietnamese setting. **Must be cited in Related Work and Discussion.**

### 6.6. Papers already in hand — verification status

| # | Paper | Status |
|---|---|---|
| 1 | Hu et al. 2022 (LoRA) | ✅ in hand |
| 2 | Zhang et al. 2023 (AdaLoRA) | ✅ in hand, ICLR 2023 |
| 3 | Kalajdzievski 2023 (rsLoRA) | ✅ in hand, arXiv:2312.03732 |
| 4 | IGU-LoRA (2024/2026) | ✅ **newly verified**, ICLR 2026 |
| 5 | BaRA (2024/2026) | ✅ **newly verified**, arXiv:2606.29184 |
| 6 | StatLoRA (2026) | ✅ **newly verified**, arXiv:2607.20205 |
| 7 | Biderman et al. 2024 (LoRA Learns Less) | ✅ TMLR 2024, arXiv:2405.09673 |
| 8 | Aghajanyan et al. 2021 (Intrinsic dim) | ✅ ACL-IJCNLP 2021, arXiv:2012.13255 |
| 9 | Nguyen & Nguyen 2020 (PhoBERT) | ✅ EMNLP 2020 Findings, arXiv:2003.00744 |
| 10 | Conneau et al. 2020 (XLM-R) | ✅ ACL 2020, arXiv:1911.02116 |
| 11 | Learning Rate Matters (2026) | ✅ **newly verified**, arXiv:2602.04998 |
| 12 | BiLoRA (2024) | ✅ **newly added**, arXiv:2403.13037 |
| 13 | Rethinking Rank Threshold (2026) | ✅ **newly added**, arXiv:2605.03724 |

---

## 7. Next steps

- [ ] Read IGU-LoRA, StatLoRA, BaRA carefully to pin down exactly which "importance score" is being audited (1 item still ⬜)
- [ ] Verify the remaining 4 papers (Biderman, Aghajanyan, PhoBERT, XLM-R) before writing Related Work
- [ ] Put "Rethinking the Rank Threshold" in Related Work as the closest paper