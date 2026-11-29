# Amendment v2.3.1 (2026-11-29) - written after all results were seen

This file replaces `analysis_plan_v2.3_amendment_Nov2026.md` (uploaded 2026-11-29, an earlier draft with open placeholders). It does not change H1-H3 or E1-E3. It records analyses and corrections made after the confirmatory results were seen. Dates in the project repository are the authors' own; the only OSF-verifiable date for a file is its OSF upload timestamp.

1. **Two-level paired bootstrap for H1** (resampling test sentences and seeds, 2,000 replications, saved logits): not in plan v2.0; added after the main results were seen. Post hoc. The plan registered a two-level bootstrap only for E1 (v2.1).

2. **Robustness branches named in plan v2.0 section 4 (conditions 1-2):**
   a. Second-best-LR branch, XLM-R, 6 epochs, 80 runs (second-best LRs: rank 1 = 2e-3, 4 = 1e-3, 8 = 5e-4, 16 = 5e-4, 32 = 2e-4): total F1 effect +0.0417 (90% CI [+0.0043, +0.0791]); total NLL effect -0.0165 (90% CI [-0.0535, +0.0205]). H1 does not retain its conclusion under this branch. The difference is driven by rank 1 at 2e-3 (mean Macro-F1 0.801 vs 0.838 at its selected LR); for ranks 4-32 the means are 0.840-0.847 with no monotone trend.
   b. Fixed-LR branch (2e-4): named in the plan as a robustness check, not as a registered test.

3. **Corrections to the manuscript:** Table 3 total row (neutral F1 total at 6 epochs = -0.0098; 3-epoch Macro-F1 total = -0.0202); Table 6B XLM-R mean F1 = 0.8389 (80/80 runs, 6 epochs); "one to two neutral sentences" replaced by "about three" (about 0.01 neutral-class F1 per corrected sentence, 67 neutral test sentences).

4. **Near-duplicates in the test split** (TF-IDF char_wb 3-5-gram, cosine >= 0.95 against the training set). Re-running `code/analyze_v7_drop_dup.py` on 2026-11-29 flags 60 of 1,599 test sentences (3.75%), leaving 1,539; this is the set used for the sensitivity analysis in the manuscript. Plan v2.0 section 9 and the repository file `near_dup_vsfc.json` report 3.81% (61 sentences) from an earlier scan variant; the one-sentence difference is not explained. On the 1,539-sentence set the mean test Macro-F1 at ranks 1, 4, 8, 16, 32 is 0.8356, 0.8430, 0.8313, 0.8379, 0.8325 (6 epochs, 16 seeds), i.e. a slope-based total effect of about -0.0037, consistent with the -0.004 in the manuscript. The two-level interval on this set was not printed by the script and is reported in the manuscript as unchanged, to be confirmed.

5. **Files uploaded to OSF late, on 2026-11-29**, unchanged from the repository versions apart from a provenance note:
   - `analysis_plan_v2.1_extension.md` (EXT-1, authored 2026-10-26; the authors had already seen earlier four-rank, 8-seed PhoBERT results);
   - `analysis_plan_v2.0_section9_repo_rows_Oct2026.md` (rows of v2.0 section 9 dated 2026-10-17 and 2026-10-26, including the one-step LR-grid extension rule).

   The OSF copy of `analysis_plan_v2.0.md` (2026-10-16) is unchanged.
