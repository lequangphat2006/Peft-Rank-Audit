\# Calibration audit + plan for finishing the reviewer responses



Internal document. Summary of the results of re-running `code/ext\_plot\_reliability\_all.py`

(16 seeds × 5 ranks × 2 models, T fit on the calibration split) and the plan for handling the

remaining 8 reviewer points. Last updated: 2026-11-16.



\---



\## PART A — CALIBRATION RESULTS (DONE)



\### A.1. Consistency check



Raw NLL from the script matches Table 3 of the paper exactly:



| Rank | NLL raw (script) | NLL raw (Table 3) | Match |

|---|---|---|---|

| XLM-R r=1  | 0.2089 | 0.2089 | ✅ |

| XLM-R r=4  | 0.2102 | 0.2102 | ✅ |

| XLM-R r=8  | 0.2087 | 0.2087 | ✅ |

| XLM-R r=16 | 0.2148 | 0.2148 | ✅ |

| XLM-R r=32 | 0.2127 | 0.2127 | ✅ |



`n=16` in every cell. T lies within 1.50–1.70. The numbers are usable.



\### A.2. Four new findings



\*\*Finding 1 — the NLL trend after rescaling differs between the two encoders.\*\*



| | NLL raw r1→r32 | NLL TS r1→r32 | Interpretation |

|---|---|---|---|

| XLM-R  | +0.0038 | \*\*+0.0080\*\* | The trend doubles → not uniform overconfidence |

| PhoBERT | +0.0163 | \*\*+0.0037\*\* | The trend shrinks 4× → mostly overconfidence that rescaling can fix |



Directly reinforces the argument of section 5.3: "NLL increase is not just a simple

overconfidence that rescaling can remove" — but only true for XLM-R,

not for PhoBERT. This is new evidence for the "model dependence"

claim in Contribution 3.



\*\*Finding 2 — ECE does not keep up with NLL.\*\*



| | ECE raw r1→r32 | NLL raw r1→r32 | Consistent? |

|---|---|---|---|

| XLM-R  | 0.0360 → 0.0355 (\*\*−0.0005\*\*) | +0.0038 | ❌ Opposite direction |

| PhoBERT | 0.0372 → 0.0423 (\*\*+0.0051\*\*) | +0.0163 | ✅ Same direction |



→ NLL cannot be replaced by ECE in an audit. An audit using only ECE would

reach the opposite conclusion for XLM-R.



\*\*Finding 3 — ECE is non-monotone, with differences within \~2 seed SD.\*\*



| | ECE raw range | SD within rank | Max difference / SD |

|---|---|---|---|

| XLM-R  | 0.0336–0.0372 | 0.002–0.003 | \~1.7 |

| PhoBERT | 0.0372–0.0423 | 0.003 | \~1.7 |



→ Do not write "ECE changes with rank" without a test. Write:

"ECE shows no monotone rank trend; the range across ranks is within

about two seed standard deviations for both encoders."



\*\*Warning:\*\* XLM-R r=8 has the lowest raw ECE (0.0336) and the lowest raw NLL

(0.2087). Do NOT write "rank 8 calibrates best" — this is the rank

with the lowest LR in the extended grid (1e-4), coinciding with reviewer point #3 about

LR selection noise. Say only "non-monotone".



\*\*Finding 4 — PhoBERT is harder to calibrate than XLM-R.\*\*



| | ECE raw → TS | Reduction |

|---|---|---|

| XLM-R  | 0.0336–0.0372 → 0.0125–0.0154 | 58–63% |

| PhoBERT | 0.0372–0.0423 → 0.0173–0.0212 | 47–54% |



→ This may be because differences in tokenizer/segmenter affect the confidence distribution.

One short sentence of discussion in section 5.3 is enough.



\### A.3. Three places in the paper that MUST be fixed



| Location | Current sentence | Change to |

|---|---|---|

| Section 5.3, sentence 2 | "T between 1.50 and 1.62" | "T = 1.50–1.62 for XLM-R and 1.53–1.70 for PhoBERT" |

| Section 5.3, sentence 3 | "ECE to 0.0125–0.0154" | "ECE to 0.0125–0.0154 (XLM-R) and 0.0173–0.0212 (PhoBERT)" |

| Section 5.3, last sentence | "(+0.0071, 95% CI \[+0.0038, +0.0103])" | Re-check how it is computed; if it is an endpoint difference → "+0.0080" |



\### A.4. Table 4 — paste directly



| Model | Rank | LR | ECE raw | T | ECE TS | NLL raw | NLL TS |

|---|---|---|---|---|---|---|---|

| XLM-R | 1 | 1e-3 | 0.0360 ± 0.0028 | 1.58 | 0.0151 ± 0.0031 | 0.2089 | 0.1732 |

| XLM-R | 4 | 5e-4 | 0.0353 ± 0.0023 | 1.62 | 0.0142 ± 0.0036 | 0.2102 | 0.1709 |

| XLM-R | 8 | 1e-4 | 0.0336 ± 0.0021 | 1.50 | 0.0125 ± 0.0029 | 0.2087 | 0.1795 |

| XLM-R | 16 | 2e-4 | 0.0372 ± 0.0019 | 1.62 | 0.0154 ± 0.0026 | 0.2148 | 0.1733 |

| XLM-R | 32 | 5e-5 | 0.0355 ± 0.0021 | 1.50 | 0.0139 ± 0.0024 | 0.2127 | 0.1812 |

| PhoBERT | 1 | 5e-4 | 0.0372 ± 0.0032 | 1.59 | 0.0174 ± 0.0026 | 0.2198 | 0.1871 |

| PhoBERT | 4 | 5e-4 | 0.0405 ± 0.0025 | 1.70 | 0.0195 ± 0.0031 | 0.2337 | 0.1865 |

| PhoBERT | 8 | 1e-4 | 0.0378 ± 0.0025 | 1.53 | 0.0173 ± 0.0036 | 0.2260 | 0.1954 |

| PhoBERT | 16 | 1e-4 | 0.0396 ± 0.0028 | 1.58 | 0.0209 ± 0.0040 | 0.2261 | 0.1903 |

| PhoBERT | 32 | 1e-4 | 0.0423 ± 0.0027 | 1.64 | 0.0212 ± 0.0033 | 0.2361 | 0.1908 |



\*\*Caption:\*\* Table 4: Calibration audit on the test split, mean ± SD over

16 seeds. T is fitted on the calibration split per seed. NLL raw matches

Table 3 exactly. Raw ECE is non-monotone in rank; the rank range is

within \~2 SD of seed variability for both encoders. Temperature scaling

reduces ECE by 58–63% (XLM-R) and 47–54% (PhoBERT). The NLL trend

survives rescaling for XLM-R and steepens (raw +0.0038, scaled +0.0080),

but shrinks for PhoBERT (raw +0.0163, scaled +0.0037).



\### A.5. Captions for the two figures



\*\*Fig. 3\*\* (`fig\_reliability\_all\_ranks`):

> Reliability diagrams (15 equal-width bins) for all five global LoRA

> ranks and both encoders, before (grey) and after (dark) temperature

> scaling. T is fitted on the calibration split; the panel shows the

> seed with median raw ECE. Title reports mean ECE before → after across

> 16 seeds. Dashed line = perfect calibration.



\*\*Fig. 4\*\* (`fig\_ece\_vs\_rank`):

> Expected calibration error versus global LoRA rank on a log2 axis,

> before (dashed) and after (solid) temperature scaling, mean over 16

> seeds. Raw ECE is non-monotone in rank for XLM-R and rises only

> slightly for PhoBERT; the range across ranks is within about two seed

> standard deviations. Compare with the NLL trend in Table 3, which is

> in the opposite direction for XLM-R.



\### A.6. Section 5.3 paragraph — rewritten (using the real numbers)



> At 6 epochs NLL rises with rank by +0.0049 over the full range for

> XLM-R (95% CI \[+0.0010, +0.0087]; p^Holm = 0.014), about 2% of NLL and

> below the practical margin of 0.01. Raw ECE is 0.0336–0.0372 for

> XLM-R and 0.0372–0.0423 for PhoBERT (Table 4, Fig. 3), with no

> monotone trend; the range across ranks is within about two seed

> standard deviations (SD ≤ 0.003) for both encoders. Temperature

> scaling fitted on the calibration split (T = 1.50–1.62 for XLM-R,

> 1.53–1.70 for PhoBERT) reduces ECE by 58–63% and 47–54%

> respectively, to 0.0125–0.0154 and 0.0173–0.0212, and lowers NLL to

> 0.171–0.181 and 0.187–0.195. Three observations bear on the rank

> question. First, the NLL trend survives rescaling for XLM-R and in

> fact steepens (raw +0.0038, scaled +0.0080), so it is not a uniform

> overconfidence removable by a single temperature; for PhoBERT the

> opposite holds (raw +0.0163, scaled +0.0037). Second, ECE and NLL

> disagree in direction for XLM-R (ECE −0.0005, NLL +0.0038 from rank 1

> to 32), so an ECE-only audit would have suggested the opposite

> conclusion; the two metrics capture different aspects of probabilistic

> quality. Third, PhoBERT is harder to recalibrate than XLM-R (residual

> ECE 0.017–0.021 versus 0.013–0.015), possibly reflecting tokeniser and

> segmentation differences that affect the confidence distribution. We

> return to the role of α = 2r in Section 5.8.



\---



\## PART B — EIGHT REMAINING REVIEWER POINTS



\### B.1. Session effect (#1 — MOST SERIOUS)



\*\*Issue raised by the reviewer:\*\*

\- XLM-R is identical to 6 digits between R1 and T2 → deterministic pipeline.

\- PhoBERT deviates by \~0.02 F1 (0.04–0.05 calibration) with the same code/seed/LR.

\- The word-segmented input was not saved → cannot be verified.

\- E3 changed from p=0.97 to p=0.0007 between the two runs.

\- Need to clarify whether T2 XLM-R was re-run or reused.



\*\*To do:\*\*



1\. Run `code/ext\_session\_effect\_diagnostic.py` (see Part C) to check

&#x20;  bit-identical between R1/T2 (XLM-R) and B1X/T2 (PhoBERT). Expected results:

&#x20;  - XLM-R: max |Δlogit| = 0 → confirms determinism.

&#x20;  - PhoBERT: max |Δlogit| > 0, measure the % of samples that differ.

&#x20;  - Gold labels: must be identical (same split).

2\. Check the git/run logs: did T2 XLM-R really re-run? If it was reused

&#x20;  → change section 3.6(e) to "re-ran PhoBERT; XLM-R reused R1 logits

&#x20;  after verifying bit-identical output".

3\. Add a Limitations paragraph (see the text below).

4\. Downgrade the E3 conclusion: if p changed from 0.97 → 0.0007, E3 can no longer be treated as

&#x20;  confirmatory. Change the framing to "exploratory, sensitive to session".



\*\*Text for Limitations (section 6.x):\*\*



> A diagnostic comparison of R1 and T2 logits (Appendix D) shows that

> XLM-R output is bit-identical between the two sessions for all 16

> seeds, confirming that the training pipeline is deterministic given

> identical inputs. For PhoBERT, however, logits differ on X% of test

> samples (mean |Δlogit| = Y) despite identical code, seed and LR. The

> most likely sources are segmentation or tokeniser version drift, but

> we cannot confirm this retroactively because tokenised inputs were not

> saved. We have added SHA256 hashing of the tokenised text, per seed,

> to the pipeline and will save tokenised inputs for all future runs.

> The consequence is that the 16-seed confidence intervals in this paper

> measure training variance only; they underestimate the true

> between-session uncertainty, and the PhoBERT extension (E1–E3) has not

> been independently replicated. We have therefore downgraded the E3

> result from confirmatory to exploratory.



\### B.2. LR selection noise (#3)



\*\*Issue raised by the reviewer:\*\*

\- LR chosen on 1,598 calibration sentences (\~67 neutral), 3 seeds, coarse grid, tie 0.005.

\- The XLM-R LR map is non-monotone (1e-3, 5e-4, 1e-4, 2e-4, 5e-5).

\- Rank 8 was assigned a low LR and then became the lowest point at both 3 and 6 epochs.

\- Rank 32 chose 5e-5, at the edge of the extended grid.



\*\*To do:\*\*



1\. If per-run tuning result files exist → run

&#x20;  `code/ext\_lr\_tuning\_stability.py` (see Part C) to report the gap between the best and

&#x20;  second-best LR for each rank.

2\. If not → add a Limitations paragraph and at least report the LR map together with

&#x20;  the SD of calibration F1 in Table 2 (it currently only reports the mean).



\*\*Text for Limitations (section 6.x):\*\*



> Learning rates were selected on a 1,598-sentence calibration split

> (≈67 neutral examples) with three tuning seeds and a coarse grid. For

> XLM-R, rank 8 received the lowest LR in the grid (1e-4) and became the

> worst rank at both 3 and 6 epochs; rank 32 required the extended grid

> boundary (5e-5). We cannot fully separate the rank-8 result from

> noise in LR selection: the gap between the best and second-best LR at

> rank 8 was within the 0.005 tie threshold, so the selected LR is

> near-arbitrary. More tuning seeds or a finer grid would be needed to

> settle this. The rank-4 and rank-16 results, which received interior

> LR values, are more robust.



\### B.3. Abstract and Conclusion (#2 + #4)



\*\*#2 — The α/r = 2 condition:\*\*



Edit the Abstract, Contribution 1, and Conclusion. Specifically, change the Abstract sentence:



> ...increasing global LoRA rank provides no consistent improvement in

> Macro-F1 under rank-specific LR tuning \*\*and constant α/r = 2\*\*.



\*\*#4 — Equivalence is almost true by definition:\*\*



Edit the Abstract to put the two-level interval forward as the main result:



> Equivalence testing (TOST, δ = 0.01) showed that Macro-F1 for XLM-R

> did not change from rank 1 to 32 across seeds (-0.003, 90% CI

> \[-0.008, +0.002]); \*\*when test-set sampling noise is added, the

> rank-32 minus rank-1 difference lies in \[-0.013, +0.006] F1 points,

> and equivalence is not established\*\*.



Add a sentence justifying δ in section 3.4:



> δ = 0.01 corresponds to roughly one to two neutral test sentences

> (\~67 neutral in total); it is about 1.2% of the rank-8 mean F1.



Add a direct TOST for rank 32 − rank 1 in section 5.2 (alongside the

slope estimand), and report a nonlinearity check of the estimand.



\### B.4. Positive control (#5)



\*\*Text cho Limitations:\*\*



> LoRA rank 1 already reaches 0.838 Macro-F1 versus 0.849 for full

> fine-tuning on UIT-VSFC. With only \~4% neutral examples and label

> noise in the corpus, the task may not be sensitive enough to

> distinguish ranks: a null result on this task does not imply a null

> result where rank is known to matter. A positive-control task with a

> larger label space or a harder domain is left for future work.



\### B.5. H3 is inconsistent (#6)



\*\*Issue:\*\* The summary and Contribution 2 treat H3 as confirmatory, but section 5.3

calls the 3-epoch budget exploratory and the LR for 3 epochs was not tuned.



\*\*To do:\*\* Choose one of two:



\- \*\*(A) Change the framing (quick):\*\* In the Abstract and Contribution 2, call H3

&#x20; as "a preregistered hypothesis whose confirmatory status was

&#x20; undermined by a design flaw (LR inherited from 6-epoch tuning). The

&#x20; fixed-LR branch in Section 5.4 shows the apparent interaction is not

&#x20; robust."

\- \*\*(B) Re-tune the LR for 3 epochs (expensive):\*\* Run the LR grid for 3

&#x20; epochs, 3 tuning seeds, choose a separate LR, then report H3 as truly

&#x20; confirmatory.



Recommend (A) because (B) costs \~30 GPU runs for low scientific benefit.



\### B.6. Meta-analysis (#7)



\*\*Issue:\*\* k=4, T3 only has 4 seeds, B1X and T2 share XLM-R, and one iteration

may be an artifact of the session effect.



\*\*Edit the text:\*\*



> Change "the interaction is zero" → "there is \*\*no evidence\*\* for a

> model × rank interaction".

> Add a sentence: "With k = 4 iterations and T3 contributing only 4 seeds,

> τ is imprecisely estimated; one iteration (T2) may be affected by the

> session effect discussed in Section 5.6. The pooled estimate should

> therefore be read as a summary of the available iterations, not as a

> precise null."



\### B.7. AdaLoRA not tuned (#8)



\*\*To do:\*\* Choose one of two:



\- Move it down to \*\*Appendix B\*\* ("untuned reference, not used to support

&#x20; any claim about rank").

\- Or tune the LR for AdaLoRA like the other methods, then report it.



Recommend moving it to the Appendix — fast and honest.



\### B.8. Recommending rank 4–8 (#9)



\*\*Edit section 6.3:\*\*



> Change "we recommend rank 4–8" → "small ranks (1–8) are sufficient in

> this setting; the data do not support a narrower recommendation.

> Rank 1 is statistically indistinguishable from the best rank, and

> rank 8 is the lowest of the five, so the observed ordering does not

> justify a specific range."



\### B.9. 2026 references (\[7], \[8], \[12])



\*\*To do before submission:\*\*

\- Open arXiv, enter the arXiv IDs of \[7], \[8], \[12], and confirm the author names

&#x20; and year.

\- Check that the OSF preregistration DOI (10.17605/OSF.IO/A2MN5) is still

&#x20; accessible.

\- Check the versions `peft 0.21.2`, `transformers 5.16.1`, `torch 2.13`

&#x20; — these versions seem not to exist (transformers 5.x not yet released

&#x20; in 2026?). If wrong, fix them according to the real `pip freeze`.



\---



\## PART C — SCRIPTS



\### C.1. `code/ext\_session\_effect\_diagnostic.py`



```python

"""Compare logits between two sessions (R1 vs T2 for XLM-R; B1X vs T2 for PhoBERT).



Purpose: confirm XLM-R reproduces exactly, measure the PhoBERT difference,

and check whether the gold labels match.

"""

import os, glob, hashlib

import numpy as np

from scipy.special import softmax



SEEDS\_XLM = list(range(200, 216))

SEEDS\_PHO = list(range(300, 316))



def load(path):

&#x20;   d = np.load(path)

&#x20;   return dict(

&#x20;       logits=d\["eval\_logits"],

&#x20;       gold=d\["eval\_gold"],

&#x20;       cal\_logits=d\["cal\_logits"] if "cal\_logits" in d.files else None,

&#x20;       cal\_gold=d\["cal\_gold"] if "cal\_gold" in d.files else None,

&#x20;   )



def sha(arr):

&#x20;   return hashlib.sha256(arr.tobytes()).hexdigest()\[:16]



def compare(p1, p2, label):

&#x20;   if not os.path.exists(p1) or not os.path.exists(p2):

&#x20;       print(f"  MISSING: {label}  ({os.path.basename(p1) if os.path.exists(p1) else '-'} | {os.path.basename(p2) if os.path.exists(p2) else '-'})")

&#x20;       return None

&#x20;   a, b = load(p1), load(p2)

&#x20;   gold\_match = np.array\_equal(a\["gold"], b\["gold"])

&#x20;   max\_diff = float(np.max(np.abs(a\["logits"].astype(np.float64) - b\["logits"].astype(np.float64))))

&#x20;   n\_diff = int(np.sum(np.any(a\["logits"] != b\["logits"], axis=1)))

&#x20;   p\_a = softmax(a\["logits"].astype(np.float64), axis=1).max(1)

&#x20;   p\_b = softmax(b\["logits"].astype(np.float64), axis=1).max(1)

&#x20;   corr = float(np.corrcoef(p\_a, p\_b)\[0, 1])

&#x20;   print(f"  {label}: gold\_match={gold\_match}  max|Δlogit|={max\_diff:.8f}  "

&#x20;         f"n\_diff={n\_diff}/{len(a\['logits'])}  corr(max\_prob)={corr:.8f}  "

&#x20;         f"sha(gold)={sha(a\['gold'])}/{sha(b\['gold'])}")

&#x20;   return dict(max\_diff=max\_diff, n\_diff=n\_diff, gold\_match=gold\_match)



def main():

&#x20;   print("="\*70)

&#x20;   print("XLM-R: R1 vs T2 (must be bit-identical if the pipeline is deterministic)")

&#x20;   print("="\*70)

&#x20;   for s in SEEDS\_XLM:

&#x20;       p1 = glob.glob(f"results/ext/xlmr/logits/R1\_\_s{s}\_\_global\_\_L-1\_\_r1\_\_e6\_\_\*.npz")

&#x20;       p2 = glob.glob(f"results/ext/xlmr/logits/T2\_XLM\_\_s{s}\_\_global\_\_L-1\_\_r1\_\_e6\_\_\*.npz")

&#x20;       if p1 and p2:

&#x20;           compare(p1\[0], p2\[0], f"XLM-R s{s} r1")



&#x20;   print()

&#x20;   print("="\*70)

&#x20;   print("PhoBERT: B1X vs T2 (nghi ngo session effect)")

&#x20;   print("="\*70)

&#x20;   for s in SEEDS\_PHO:

&#x20;       # B1X may have many different names; use a broad glob

&#x20;       cands = (glob.glob(f"results/ext/phobert/logits/B1X\*s{s}\*r1\*.npz") or

&#x20;                glob.glob(f"results/ext/phobert/logits/\*s{s}\*r1\*e6\*.npz"))

&#x20;       # loai T2 ra khoi cands

&#x20;       cands = \[c for c in cands if "T2\_" not in c]

&#x20;       p2 = glob.glob(f"results/ext/phobert/logits/T2\_PHO\_\_s{s}\_\_global\_\_L-1\_\_r1\_\_e6\_\_\*.npz")

&#x20;       if cands and p2:

&#x20;           compare(cands\[0], p2\[0], f"PhoBERT s{s} r1")



if \_\_name\_\_ == "\_\_main\_\_":

&#x20;   main()

