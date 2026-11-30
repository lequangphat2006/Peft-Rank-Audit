# Roadmap v2 — LoRA rank, discrimination and calibration

> This topic direction replaces the original "capacity need" direction; for reasons and comparison see `docs/pivot_v2.md`. The number of seeds, δ and the metrics follow `docs/analysis_plan.md` (the authoritative source where they differ).

*Updated: 2026-10-15. Replaces earlier roadmaps. All time figures are estimates from the pilot (~138 seconds/epoch/run on one T4: 3 epochs ≈ 6.9 minutes, 6 epochs ≈ 13.8 minutes) and must be re-measured on the first run.*

## 1. Research question (changed)

From "can capacity need be measured" to: **what does LoRA rank do to Macro-F1 and NLL, and does the effect depend on the training budget?** Reason: the existing exploratory data show F1 unchanged by rank (−0.0013 [−0.0051, +0.0025]) while NLL is slightly worse (+0.0071 [+0.0035, +0.0107]), and no difference between modules was detected. Everything remains exploratory until confirmed on new seeds.

## 2. Decisions needed before running (Phase 0)

1. **Loss.** The current code uses unweighted cross-entropy (`model(..., labels=y).loss`). The README and `docs/decisions.md` say "class-weighted CE". The two contradict each other. Proposal: keep unweighted (consistent with all existing results) and fix the docs. The `--class_weight balanced` flag is available if you want to try it separately as an experiment.
2. **Precision on the T4.** `auto` picks bf16 when `torch.cuda.is_bf16_supported()` returns True. The T4 has no native bf16, so it may be running emulated bf16 (slow). Run one check command on Kaggle: `python -c "import torch;print(torch.cuda.get_device_capability(0), torch.cuda.is_bf16_supported())"`. If it is necessary to switch to `--precision fp16`, change it for **all** of Phase 1 (no mixing), and treat the old results as reference only.
3. **δ and the primary metric.** See `docs/analysis_plan.md` section 4. Send to Dr. Huyên for review before locking.
4. **Topic labels.** Check whether the raw UIT-VSFC file has a topic column and the class distribution (needed to run R2). `run_pilot.py` v2 already supports K ≠ 3.

## 3. Phase 0 — Preparation (2–3 days, 0 GPU)

| Step | Task | Result |
|---|---|---|
| 0.1 | DONE: `run_pilot.py` v2, `test_run_pilot.py`, `analyze_global.py`, `power_global_sweep.py` are in `code/`; `analysis_plan.md`, `roadmap_v2.md` are in `docs/`. Version v1 was not renamed to a separate file but is traceable through git history (the commit before `Add Stage 1c v2/v3/v4 analysis + global sweep + docs`) | The repo has v1 for traceability |
| 0.2 | `python -m pytest code/test_run_pilot.py code/test_rankcap.py -v` on a local machine (CPU, ~1–2 minutes) | 15 tests pass |
| 0.3 | Decide the section 2 items (loss, precision, δ). Loss and δ are settled and the docs fixed (2026-10-15); precision and topic labels remain open (`pivot_v2.md` section 8) | Docs match code |
| 0.4 | Dr. Huyên reviews `analysis_plan.md`; commit and `git tag analysis-plan-v1` | Plan locked, dated |
| 0.5 | DONE (2026-10-15): `python code/power_global_sweep.py results/pilot/stage1c_merged.csv --delta_f1 0.005 0.0075 0.01 --nll_effect 0.007`. Result: δ = 0.005 is infeasible (maximum power 0.19 at N = 16); δ = 0.01 reaches 0.95 at N = 16; N = 16 gives NLL power 0.87 (N = 12: 0.772) | N = 16 seeds, δ = 0.01 |
| 0.6 | DONE (2026-10-15, PASS): 2 runs at rank 1 and 32, 3 epochs, cell `SMOKE`; ~398 and ~468 seconds/run; `logits/*.npz`, `epochwise/*.json`, `.meta.jsonl` present | Real timing matches the ~400 second estimate |

## 4. Phase 1 — Confirmatory global sweep (≈ 22 GPU-hours for 1a; ≈ 25 including 1b)

**1a. Design:** rank {1, 4, 16, 32} × epoch {3, 6} × seeds 200–215 (16 seeds), cell `R1`. 128 runs, ≈ 22.1 GPU-hours, ≈ 11 real hours on 2×T4. Run two equal batches: seeds 200–207 (64 runs), then seeds 208–215 (64 runs; change the `--seeds` list in the command below), **do not analyze H1–H3 between the two batches**. After batch 1 only `power_global_sweep.py` may be run to look at the residual SD; if the residual SD > 0.009, extend to 20 seeds (216–219) per `analysis_plan.md` section 6.

```bash
# Kaggle, one process per GPU (re-run exactly this command if interrupted; run_id lets it skip finished runs)
cd /kaggle/working/code
CUDA_VISIBLE_DEVICES=0 python run_pilot.py --data_dir /kaggle/working/data/vsfc_sent --model FacebookAI/xlm-roberta-base \
  --cell R1 --sweep_global --ranks 1 4 16 32 --epochs_list 3 6 --seeds 200 201 202 203 204 205 206 207 \
  --shard 0/2 --out /kaggle/working/results/global_gpu0.csv &
CUDA_VISIBLE_DEVICES=1 python run_pilot.py --data_dir /kaggle/working/data/vsfc_sent --model FacebookAI/xlm-roberta-base \
  --cell R1 --sweep_global --ranks 1 4 16 32 --epochs_list 3 6 --seeds 200 201 202 203 204 205 206 207 \
  --shard 1/2 --out /kaggle/working/results/global_gpu1.csv &
wait
```

Merge: `pd.concat([pd.read_csv(p) for p in (gpu0, gpu1)])` then save `global_merged.csv` (v2 has a `run_id` column; do not use the old `merge_results.py` if it assumes the v1 columns).

A Kaggle session lasts at most ~12 hours and has a weekly GPU quota: check the remaining quota before running and save `/kaggle/working/results` to a Dataset after each batch.

**1b. LR check (≈ 2.3 GPU-hours):** add `--lr_list 2e-4 5e-4 --ranks 1 32 --epochs_list 6 --seeds 200 201 202 203 204 --cell R1`. Existing LR 2e-4 runs are skipped automatically (same `run_id`). Purpose: check whether small ranks are disadvantaged because the LR was fixed at rank 8. Exploratory, not part of the confirmatory family.

**Analysis after 16 seeds:**
```bash
python code/analyze_global.py results/global/global_merged.csv --primary_epochs 6 --delta_f1 0.01 \
  --logits_dir results/global/logits --out results/analysis/global_v1.json
```

## 5. Phase 2 — Replication on a second task (≈ 7.4 GPU-hours)

UIT-VSFC **topic** (same text and model, different labels), cell `R2`, rank {1, 4, 16, 32}, 6 epochs, seeds 300–307 (32 runs). Use the same `analyze_global.py` (only one budget, so H3 is dropped). This is a planned replication, with nothing adjusted after seeing the R1 results. If the raw file has no topic labels, use AG News and state clearly that language and task are mixed.

## 6. Phase 3 — Calibration analysis (0 GPU)

Temperature scaling is already in `analyze_global.py` (exploratory part). Reading: if the rank effect on NLL disappears after temperature adjustment, it is overconfidence, not capacity. This content relates directly to Paper B (PEFT calibration), so consider moving it to Paper B if it is too long for Paper A.

## 7. Decision gates after Phase 1

| Result | Action |
|---|---|
| H1 met, H2 met | Main paper: "rank does not affect discrimination, slightly hurts calibration in this setting". Run R2 |
| H1 not met, F1 increases with rank | Global rank has an effect → per-module allocation is worth revisiting (use Stage 1c and `--sweep_types`) |
| H3 met | Main paper: "rank sensitivity depends on the budget". Add a 10-epoch budget for 2 ranks (1 and 32) to draw the curve |
| H1 not met and CI wide | Report "insufficient evidence"; add seeds only if declared in section 6 of the analysis plan |
| H2 not met | Drop the NLL claim, keep F1 |

## 8. What not to do

- Do not run 12 epochs; do not reuse seeds 100–114 for confirmation.
- Do not change the primary metric, δ or the test family after seeing new data; every change goes into section 9 of `analysis_plan.md`.
- Do not expand to module level before knowing whether global rank has an effect.
- Do not write "capacity need does not exist", "AdaLoRA optimizes on noise", "the first test".

## 9. The paper

The scope must be stated clearly: one model (XLM-R-base), Vietnamese, two tasks, 3–6 epochs, fixed LR. Suggested structure: (1) motivation and question, (2) design and pre-registered plan, (3) exploratory findings (clearly labeled exploratory), (4) confirmatory results, (5) calibration, (6) limitations (one model, fixed split, LR fixed at rank 8, class imbalance with ~4% neutral). No commitment to a journal tier; decide where to submit after the confirmatory results are in. Update the literature review (IGU-LoRA, BaRA, StatLoRA, RSLoRA) right before submission.

## 10. Cost and schedule

| Item | Runs | GPU-hours | Real time (2×T4) |
|---|---|---|---|
| 1a Global sweep (16 seeds × 4 ranks × 2 budgets) | 128 | ~22.1 | ~11 hours |
| 1b LR check (new LR 5e-4 runs only) | 10 | ~2.3 | ~1.2 hours |
| 2 VSFC topic replication | 32 | ~7.4 | ~3.7 hours |
| **Total** | 170 | **~32** | **~16 hours** |

If the residual SD after batch 1 exceeds 0.009 and must be extended to 20 seeds (216–219): add 32 runs (~5.5 GPU-hours). Time estimated from ~138 seconds/epoch/run; the smoke test gave ~398–468 seconds/run for 3 epochs.

| Week | Task |
|---|---|
| 1 | Phase 0: fix docs, tests, Dr. Huyên approves, lock the plan, Kaggle smoke test |
| 2 | Phase 1a (2 batches) + 1b |
| 3 | H1–H3 analysis; Phase 2 (R2); Phase 3 |
| 4–6 | Write the draft; tables, figures; literature review |

## 11. Checklist before each batch

- [ ] `git status` is clean and the commit hash is recorded in the CSV (`git` has no `+dirty`).
- [ ] The same `--precision`, `--lr`, `--class_weight` for every run of a comparison.
- [ ] Each GPU process has its own `--shard i/n` and its own `--out`.
- [ ] The Kaggle GPU quota is sufficient; results are saved to a Dataset after each batch.
- [ ] The number of runs in the CSV = the expected number (128 for 1a); no duplicate `run_id`.

## Appendix — CHANGELOG entry to paste

```
## 2026-10-15 — Cycle 2a (Preparing Phase 1: global rank sweep)
- run_pilot.py v2: --sweep_global, --shard, --epochs_list/--lr_list, calibration + test evaluation,
  saves logits (.npz) and epochwise (.json), run_id as the resume key, metadata (git, precision, versions).
- Finding: docs said class-weighted CE but the code uses unweighted CE (agreed: keep unweighted CE, fix the docs).
- Added: analyze_global.py, power_global_sweep.py, docs/analysis_plan.md, docs/roadmap_v2.md.
- Exploratory result (not yet confirmed): pooled F1 rank 1->32 = -0.0013 [-0.0051, +0.0025]; NLL = +0.0071 [+0.0035, +0.0107].
```
