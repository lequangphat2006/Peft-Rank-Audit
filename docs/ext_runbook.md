# EXT-1 — Runbook (step-by-step operating guide)

Note: the time estimates use ~260 seconds per 6-epoch run (measured in R1: 257–263 s; B1 PhoBERT ~245 s) on a T4. They are upper bounds because many runs are reused thanks to resume.

## 0. Preparation (one time)
1. Get the code and data again: `peft-rank-audit` (this zip), the `vsfc_sent` data folder (XLM-R), and the word-segmented PhoBERT version (column `text` = `text_seg`; use exactly the folder used for the old B1).
2. Install the exact versions: `peft==0.21.2`, `transformers==5.16.1` (as in R1). Do not mix fp16/fp32 within one comparison.
3. Set the variables: `DATA_P`, `DATA_X`, `NGPU` (see the top of `scripts/run_ext_phobert.sh`).
4. Run `python -m pytest code/test_ext_analysis.py -q` (14 tests, no GPU needed).
5. Run `bash scripts/run_ext_phobert.sh preflight_pre`.
6. **Update the OSF registration** with `docs/ext_osf_amendment.md`, and set the git tag `analysis-plan-v2.1` **before running the first run**.

## 1. Level P1 (mandatory) — tune the LR, then the main run
| Step | Command | Runs | GPU hours (upper bound) |
|---|---|---|---|
| 1 | `bash scripts/run_ext_phobert.sh tune_base` | 60 | 4.3 |
| 2 | `bash scripts/run_ext_phobert.sh lr_rule_base` → prints the ranks that need extension | — | — |
| 3 | `EXT_LOW_RANKS="…" EXT_HIGH_RANKS="…" bash scripts/run_ext_phobert.sh tune_ext` | ≤ 15 (usually 6–9) | ≤ 1.1 |
| 4 | `bash scripts/run_ext_phobert.sh lr_rule_final` → `phobert_lr_map_v2.json` with all 5 ranks | — | — |
| 5 | `bash scripts/run_ext_phobert.sh preflight_main` (must report 0 errors, dry_run exactly 80 runs) | — | — |
| 6 | `bash scripts/run_ext_phobert.sh final` | 80 | 5.8 |
| 7 | `bash scripts/run_ext_phobert.sh merge_final` (must report `complete=True`) | — | — |
Total P1 ≤ 155 runs ≈ 11.2 GPU hours (≈ 5.6 wall-clock hours with 2 GPUs).

## 2. Level P2 (strongly recommended) — robustness
| Group | Command | Max runs | GPU hours |
|---|---|---|---|
| Fixed LR 2e-4 | `… robust_fixed` | PhoBERT 40 + XLM-R 16 | 4.0 |
| Second-best LR | `… robust_second` | PhoBERT 40 + XLM-R 40 | 5.8 |
| α sensitivity | `… alpha` | 24 + 24 | 3.5 |
Total P2 ≤ 184 runs ≈ 13.3 GPU hours. **P1 + P2 ≈ 24.5 GPU hours** (≈ 12 wall-clock hours with 2 GPUs).

## 3. Level P3 (optional)
`… three_epoch`: PhoBERT 3 epochs, 80 runs, ≈ 2.9 hours (3 epochs ≈ 132 s/run). Only do this if the instructor wants H3 compared for PhoBERT.

## 4. Analysis
`bash scripts/run_ext_phobert.sh analyze` calls in order: `ext_analyze_phobert.py` (description + robustness), `ext_confirmatory.py` (E1–E3, Holm, two-level bootstrap, decision rule), `ext_calibration.py`, `ext_deltaw.py`, `ext_alpha.py`, `ext_make_figures.py`. Results go to `results/ext/phobert/` and `figures/fig13–fig15`.

## 5. Common pitfalls
- **An LR map missing a rank → the rank is skipped silently.** Always run `preflight_main` before `final`.
- **Tuning seeds ≠ main-run seeds.** Preflight checks this.
- **Resume by `run_id`**: re-running a stage is safe; seeds are split across GPUs by `seed % NGPU`, so nothing is run twice across stages. If you change `NGPU` midway, merge with `ext_merge.py` (dedupes run_id) and accept that a few runs may be redundant.
- **Logits and ΔW of the old B1 are not in the repo** → the paired bootstrap and calibration for PhoBERT can only be done with B1X (re-run, with full logits).
- **Crashes (F1 < 0.25)**: keep them as they are; do not re-run to "fix" them.
- **Do not add seeds after seeing results.**

## 6. Suggested schedule (today is 26/10/2026, deadline end of year)
| Week | Task |
|---|---|
| 26/10–1/11 | OSF + tag v2.1; tests; preflight; start `tune_base` |
| 2/11–8/11 | `lr_rule_base`, `tune_ext`, `lr_rule_final`; start `final` |
| 9/11–22/11 | finish `final`, P2 (`robust_*`, `alpha`) |
| 23/11–6/12 | `analyze`, figures, tables; review |
| 7/12–20/12 | write the paper, send to the instructor for feedback |
| 21/12–31/12 | buffer; P3 if needed; revisions |
Check the Kaggle GPU quota week by week: weeks 2 and 3 use the most.

## 7. Checklist before submission
- [ ] The `analysis-plan-v2.1` tag is dated before the first run; OSF is updated.
- [ ] All runs use the same commit and library versions; the `git` column has exactly one value.
- [ ] `merge_final` reports `complete=True` (80 runs); the manifest is committed.
- [ ] Report both the 8-seed and 16-seed results, and the crashed runs.
- [ ] The design parity table (A) and the confounders (B) appear in the paper.
- [ ] H3 is stated as tested only for XLM-R (if P3 is not run).
- [ ] Fix overstated sentences in the CHANGELOG/manuscript ("proves", "H3 is robust").
