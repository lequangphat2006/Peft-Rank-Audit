# Amendment v2.3.2 (2026-11-29) - two-level interval for H1 computed; written after all results were seen

This file adds to `analysis_plan_v2.3.1_amendment_Nov2026.md` (uploaded 2026-11-29) and does not replace it. It supersedes only the last sentence of item 4 of v2.3.1 ("The two-level interval on this set was not printed by the script and is reported in the manuscript as unchanged, to be confirmed"). It does not change H1-H3 or E1-E3. Dates in the project repository are the authors' own; the only OSF-verifiable date for a file is its OSF upload timestamp.

1. **Script.** The two-level paired bootstrap for H1 (post hoc, see v2.3.1 item 1) is now computed by `code/analyze_h1_two_level.py` (repository), run on 2026-11-29 with 2,000 replications and seed 12345, on the saved logits of the 80 confirmatory XLM-R runs (5 ranks x 16 seeds, 6 epochs, seeds 200-215). In each replicate the same resampled test sentences and the same resampled seed indices are applied to every rank. The statistic is the slope of Macro-F1 on log2(rank) times (log2 32 - log2 1), as in `ext_confirmatory.py`. Intervals are percentile intervals. The console output is saved as `results/analysis/h1_two_level_1539.txt`.

2. **Results (total effect of rank 1 to 32 on Macro-F1; 90% percentile intervals).**

   | Test set | Point estimate | Two-level | Test sentences only | Seeds only (bootstrap) |
   |---|---|---|---|---|
   | All 1,599 sentences | -0.0034 | [-0.0139, +0.0070] | [-0.0124, +0.0053] | [-0.0074, +0.0004] |
   | 1,539 sentences (60 near-duplicates removed) | -0.0037 | [-0.0147, +0.0070] | [-0.0131, +0.0050] | [-0.0078, +0.0002] |

   95% two-level intervals: [-0.0161, +0.0088] (1,599) and [-0.0166, +0.0094] (1,539). Mean Macro-F1 at ranks 1, 4, 8, 16, 32 on the full test set: 0.8384, 0.8456, 0.8341, 0.8410, 0.8354; on the 1,539-sentence set: 0.8356, 0.8430, 0.8313, 0.8379, 0.8325 (identical to v2.3.1 item 4). The near-duplicate scan flags 60 sentences, as in v2.3.1.

3. **Correction to the manuscript.** An earlier draft reported the 90% two-level interval as [-0.013, +0.006] for both test sets ("the same interval"). The script that produced those numbers is not in the repository and the numbers could not be reproduced. They are replaced by the values in item 2: [-0.014, +0.007] (1,599 sentences) and [-0.015, +0.007] (1,539 sentences). The conclusion is unchanged: equivalence within +-0.01 holds when only seed variability is considered and is not established once test-sentence sampling is included, since the lower limit of the two-level interval lies beyond -0.01. This is not evidence of non-equivalence.

4. **Note on seed-only intervals.** The seed-only bootstrap interval in item 2 is a different estimator from the seed-level OLS interval reported in the manuscript for H1 (90% CI [-0.008, +0.002], model with seed fixed effects). The OLS interval remains the registered analysis; the seed-only bootstrap is shown for comparison only.
