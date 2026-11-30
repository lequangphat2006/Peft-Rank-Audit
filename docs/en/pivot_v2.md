# Change of topic direction (2026-10-15): from "capacity need" to "global LoRA rank"

This document explains how the topic changed relative to proposal version 4 and implementation spec version 2 (dated 2026-10-03), why it changed, what was kept, what was dropped, and what remains open. All numbers come from `CHANGELOG.md` and `results/analysis/`.

Status: **internal proposal, not yet approved by Dr. Đinh Thị Hồng Huyên.** The new topic title in section 6 is a proposal, not a registered title.

---

## 1. Summary in five lines

1. The original topic asked: *can the capacity need of a LoRA layer be measured above seed noise, and is it stable and transferable?*
2. The pilot (125 runs) gave gate G1 = NO-GO at the single-layer level; coarser analyses (layer groups, module types) also showed no signal with 5 seeds.
3. A signal at `intermediate.dense` (ρ = 0.88, 2 seeds) disappeared when the number of epochs was increased and when seeds were increased (ρ = 0.008 at 5 seeds).
4. Therefore the question changed to: *what does global LoRA rank do to Macro-F1 and NLL, and does the effect depend on the training budget?* This is still an audit (no algorithm is proposed), but narrower and pre-registered.
5. This is **not** "still following the plan": the old plan had a fallback branch for ρ < 0.2, but that branch (layer groups, module types) was also negative, so the topic went outside the plan.

---

## 2. Timeline

| Date | Event | Result | Source |
|---|---|---|---|
| 10-03 | Proposal version 4 and spec version 2 | The pilot as a decision gate before ~420 GPU-hours | docx files |
| 10-04 | Pilot C1, 125 runs (rank 1 and 32, 3 epochs, seeds 100–104) | G1 **NO-GO** at the layer level: σ²_LR = 0, ρ = 0, power = 4.6% (effect ~0.006 vs noise ~0.013) | CHANGELOG, `G1_report.txt` |
| 10-04 | Coarse units: 3 layer groups; 6 module types | Layer-group ICC 0.03; maximum module ICC 0.26 (`intermediate.dense`) | `G1_coarse.txt`, `G1_type*.txt` |
| 10-04 | Power analysis | 5 seeds can only detect effects ≥ 0.02 | `power_analysis.txt` |
| 10-05 | Stage 1a: dose-response, 2 seeds | `intermediate.dense` monotone (ρ = 0.88, p = 0.004) | `G1_stage1a.json` |
| 10-05 | Stage 1b: 3 vs 6 epochs | The rank 1 vs 32 gap shrinks ~6 times (+0.020 down to +0.0035) | CHANGELOG |
| 10-14/15 | Stage 1c: 6 modules × 4 ranks × 5 new seeds (105–109), 6 epochs | No module is significant (Holm = 1.0); ρ of `intermediate.dense` = 0.008 | `G1_stage1c.json`, `stage1c_v2..v4.json` |
| 10-15 | Smoke test v2 on Kaggle T4 | Pass; ~400 seconds/run for 3 epochs; parameter ratio rank 32 to rank 1 = 32.0 | CHANGELOG |
| 10-15 | `roadmap_v2.md`, `analysis_plan.md`, power analysis for the global sweep | New direction, δ = 0.01, N = 16 seeds | `docs/` |

Pooled exploratory figures (6 epochs, seeds 105–109, all modules): the F1 coefficient on log2(rank) times 5 gives a total 1→32 effect of **−0.0013 [−0.0051, +0.0025]**; NLL **+0.0071 [+0.0035, +0.0107]**. This is exploratory, not confirmatory.

---

## 3. Comparison with the original topic

| Item | Proposal 4 / spec 2 (10-03) | Current (10-15) |
|---|---|---|
| Central question | Can the capacity need of a layer be measured, is it stable, is it transferable? | What does global rank do to Macro-F1 and NLL; does it depend on the training budget? |
| Unit | 12 layers, then module types | Global (the same rank for 12 layers × 6 modules). Modules remain only as the exploratory analysis E6 |
| Hypotheses | H1–H7 (measurable, stable, additive, transferable, proxy, imbalance, oracle allocation) | New H1–H3 (F1 equivalence, NLL increases with rank, rank × epoch interaction). See the mapping table in section 4 |
| Model / language | XLM-R-base on VI and EN; PhoBERT, RoBERTa for replication | XLM-R-base, Vietnamese |
| Task | 4 cells (C1–C4), then C5–C7 | R1: UIT-VSFC sentiment (main); R2: replication on a second task |
| Class imbalance | Manipulate ρ ∈ {1, 5, 20} | No manipulation; only stated as a limitation (neutral class ~4%) and per-class F1 is reported (E3) |
| Proxy (Fisher, uncertainty) | RQ2 | Dropped. May return if global rank has an effect and module-level work is worthwhile |
| Noise | Variance decomposition layer × rank vs seed | Regression `metric ~ C(seed) + log2(rank)`, TOST, interaction F-test |
| Metrics | Macro-F1, ΔF1 | Macro-F1 (primary), NLL (primary), ECE after temperature scaling (secondary) |
| Training budget | Fixed 6–8 epochs | Two budgets: 3 and 6 epochs (a variable of the experiment) |
| Seeds | 5 (pilot) | 16 confirmatory seeds (200–215), 100–114 not reused |
| Compute | ~420 core-hours | ~32 GPU-hours (see `roadmap_v2.md` section 10) |
| Paper | Paper A (RQ1–RQ3) and Paper B (calibration, Pareto) | One audit paper; the calibration part may be split into Paper B |

---

## 4. Hypothesis mapping

Version 4 used the labels H1–H7. The new hypothesis family also uses H1–H3 but with a **different meaning**. To avoid confusion, current documents use H1–H3 only in the new sense; when referring to version 4, write "H1 (v4)" and so on.

| Version 4 | Content | Fate |
|---|---|---|
| H1 (v4) | Layer × rank interaction variance > 0 | Checked in the pilot: not seen (power 4.6%). Kept as an exploratory result, no longer a confirmatory hypothesis |
| H2 (v4) | Profile stable across seeds | Split-half 0.14 (rank 1) and 0.49 (rank 32), very wide CI. No longer tested |
| H3 (v4) | Layer effects are additive | Not run |
| H4 (v4) | Profile transfers across task/language | Not run (no stable profile to transfer) |
| H5, H6 (v4) | Proxy predicts the profile; imbalance reduces the proxy | Not run |
| H7 (v4) | Oracle/proxy allocation beats the baseline | Not run; only revisit if the new H1 is not met and F1 increases with rank |

| New | Content | Test |
|---|---|---|
| H1 | The total rank 1→32 effect on Macro-F1 is equivalent to 0 at 6 epochs | TOST, δ = 0.01, Holm m = 3 |
| H2 | NLL increases with rank at 6 epochs | Coefficient > 0, one-sided, Holm m = 3 |
| H3 | The rank slope of F1 differs between 3 and 6 epochs | Interaction F-test, Holm m = 3 |

---

## 5. What was kept and what was dropped

**Kept (used for the new direction):**
- `code/rankcap.py` (per-layer LoRA configuration, `rank_pattern`, `alpha_pattern`, budget matching), `run_pilot.py` v2 (with `--sweep_global`, `--shard`, logit saving, resume), `prepare_vsfc.py`.
- UIT-VSFC sentiment data (12,780 / 1,598 / 1,599), LR 2e-4 (fixed by a grid at rank 8), Kaggle 2×T4 infrastructure.
- All pilot and Stage 1a–1c results: kept unchanged as exploratory data, recorded in the analysis log (`analysis_plan.md` section 8).

**Dropped or postponed:**
- The C1–C7 matrix (multi-task, multilingual, imbalance) and the PhoBERT/RoBERTa replication.
- Proxies (Fisher, uncertainty, effective rank, intrinsic dimension) and the theory of operating conditions (contributions 2 and 3 in the old README).
- Stage 1d (layer-group intervention, 3 groups × 2 ranks × 10 seeds): in `decisions.md` but not run, replaced by the global sweep.
- Gate G1 still exists in the history, but is no longer a gate of the current plan.

---

### Where the details of the old direction are kept

So that nothing important is lost when changing direction:

| Content | Location |
|---|---|
| Full text of proposal version 4 (formal definitions g_m(r), r*_m(δ), L_m, noise model and ρ, seven hypotheses and tests, C1–C7 design, ~420-hour budget, interpretation scenarios) | `docs/archive/proposal_v4_capacity_need.md` |
| Full text of spec version 2 (comparison with the old spec, checkpoints, per-layer LoRA configuration, `allocate_ranks`, hyperparameters, pilot procedure and G1 rule, imbalance protocol, checklist) | `docs/archive/spec_v2_pilot_and_grid.md` |
| The README before the change (three contributions, the original RQ table, pilot commands, decision table) | `docs/archive/README_pre_pivot.md` |
| Pilot and Stage 1a–1c figures and notes, with how to read them correctly | `docs/exploratory_results.md` |
| Developments over time | `CHANGELOG.md` (old entries not edited) |
| Original reports, JSON, figures | `results/analysis/` |

The three contributions of the old README (archived): (1) a formal definition of *capacity need* measured by a rank sweep; (2) validation of proxies: uncertainty vs effective rank vs intrinsic dimension; (3) a theory of operating conditions: when a proxy is reasonable, when the parameter budget matters more than the allocation.

The functions in `code/rankcap.py` serving the old direction are still there and still tested: `allocate_ranks` (scale first, round after, bounds [1, 32], total rank = 96), `make_controls` (uniform, dynamic, random, reversed, permuted), `max_feasible_N`, `feasible_imbalance`, `imbalanced_counts` (imbalance protocol ρ ∈ {1, 5, 20}), `count_lora_params`. The new direction only uses `lora_config` with a uniform rank.

Two things from version 4 are still worth keeping even in the new direction: (a) the reliability ceiling, i.e. a proxy cannot predict a profile better than the reliability of that profile itself; (b) the rule "a hypothesis that simulation shows to be underpowered is downgraded to exploratory before running". Item (b) corresponds to the stopping rule and the interpretation table in `analysis_plan.md` (sections 6 and 10). Item (a) has no place in the new plan (there is no profile to predict); just remember it if returning to the question of per-module allocation.

## 6. Topic title (fixed 2026-10-17)

### Official title

**English (used for the paper, OSF, GitHub):**
> How Much Does Global LoRA Rank Matter? A Preregistered Equivalence and Calibration Audit on XLM-R/UIT-VSFC.

**Vietnamese title, translated here into English (used for internal reports, committees):**
> What does global LoRA rank do to discrimination and calibration? A pre-registered audit on XLM-R with UIT-VSFC.

### Reasons for the choice

1. **"How Much" instead of "Does"**: the real question of H1 is the *magnitude* (equivalence test, δ = 0.01), not yes/no. "How Much" reflects the estimand correctly.
2. **"Equivalence"**: this is the difference from other LoRA papers (most use superiority tests). State it clearly in the title.
3. **"Calibration"**: reflects H2 (NLL), so readers do not mistakenly think only F1 is measured.
4. **"Across Training Budgets"**: considered but removed from the English title for brevity; it will be stated in the abstract (H3 = 3 vs 6 epochs).
5. **"Preregistered"** (1 word, matching OSF style): emphasizes reproducibility.
6. **XLM-R/UIT-VSFC** in the subtitle: makes the scope specific and avoids overclaiming about "rank in general".

### Old title (no longer used)

- *"a multi-task, multilingual, class-imbalance-aware audit of rank allocation"* — no longer matches the content (the current topic is global rank, one model, one language).
- *"Is capacity need measurable?"* — replaced by the global rank direction, see sections 1–3.

If the old title has been registered or approved anywhere (committee, university), Dr. Huyên must be told about the narrowing of scope.

### To do when the title is fixed

- Update the title in the OSF registration (if OSF allows editing) — via an update/addendum, the same way as was done for section 9.
- Rename the GitHub repo? **No** — keep `Peft-Rank-Audit` because the URL already appears in notebooks, OSF, docs. Only change the repo description if needed.
- When writing the manuscript, use the English title as is. When presenting to the committee, use the Vietnamese title.

---

## 7. What may and may not be said

Per `analysis_plan.md` section 10 and `roadmap_v2.md` section 8:

- **May say:** "In this setting (XLM-R-base, UIT-VSFC, fixed LR, 3 and 6 epochs), with 5 seeds and the units tried, no capacity need measurable above seed noise was detected; power at the layer level is 4.6%."
- **May not say:** "Capacity need does not exist"; "AdaLoRA/IGU-LoRA optimize on noise"; "the first test"; "rank does not matter" in general. The power of the module × rank interaction test in Stage 1c is unknown.

---

## 8. Open items before running Phase 1

| # | Task | Who decides | Status |
|---|---|---|---|
| 1 | Official tag `analysis-plan-v2.0` | You (full authority from Dr. Huyên) | ✅ 2026-10-16 (commit `9ce42ae`) |
| 2 | Precision on the T4: fix **fp16** | You | ✅ 2026-10-16 (benchmark bf16 21.9s vs fp16 6.7s = 3.27×) |
| 3 | VSMEC: use the UIT github or fallback `SetFit/ag_news` | You | ⏳ needed before 11-04 (level L: B1, B2) |
| 4 | Primary evaluation metric: test | You | ✅ Settled |
| 5 | Loss: unweighted CE (`--class_weight none`) | You | ✅ Settled |

### Added to section 8 (2026-10-17)

The items below were completed before running tuning seeds 401–402 and before R1:

| # | Task | Status |
|---|---|---|
| 6 | OSF pre-registration public + section 9 addendum | ✅ 2026-10-16 |
| 7 | Patch `run_pilot.py` to add `--lr_map` (LR per rank) | ✅ 2026-10-17 (commit `4148c0b`) |
| 8 | Patch `analyze_tuning.py` UTF-8 stdout (Windows cp1252) | ✅ 2026-10-17 (commit `f5a76c2`) |
| 9 | Fix the topic title (English + Vietnamese) | ✅ 2026-10-17 (section 6) |
| 10 | LR grid-extension rule (section 9 of `analysis_plan_v2.0.md`) | ✅ 2026-10-17 |
| 11 | Definition of a "crashed" run (cal F1 < 0.25) | ✅ 2026-10-17 |
| 12 | De-dup of tuning shards (seed 400 only in gpu0) | ✅ 2026-10-17 |

---

## 9. Log of document edits for consistency (2026-10-15)

| Document | Edit | Reason |
|---|---|---|
| `README.md` | Rewrote the introduction, contributions, status, RQ table, repo structure, loss, run commands, decision table, limitations | Reflect the new direction; the README still described the original topic |
| `README.md`, `docs/decisions.md` | "Class-weighted CE" changed to unweighted CE | The code uses `--class_weight none` by default; all existing results are unweighted |
| `README.md` | The pilot command said `--epochs 6`; in fact pilot C1 ran 3 epochs | The pilot used 3 epochs (CHANGELOG, 10-04); Stage 1b onward use 6 |
| `docs/analysis_plan.md` | "bf16 (native T4)" changed to "bf16, the T4 has no native bf16"; updated the H1–H3 labels; added a reference to `pivot_v2.md` | Incorrect hardware statement; avoid label collision with H1–H7 (version 4) |
| `docs/roadmap_v2.md` | 12 seeds (200–211, 96 runs) changed to 16 seeds (200–215, 128 runs); δ 0.005 changed to 0.01 in the commands; cost table recomputed | The plan (updated after the power analysis) uses N = 16 and δ = 0.01; the roadmap was written earlier |
| `code/analyze_global.py` | Default `--delta_f1` from 0.005 to 0.01 | Matches the plan; avoids accidentally running TOST at an infeasible δ. Sensitivities at 0.005 and 0.0075 run with a separate flag |
| `docs/decisions.md` | Evaluation protocol: test is primary for the confirmatory family; added the "Direction v2" section; added Stage 1c results; Stage 1d marked "not run" | Match the current plan |
| `docs/workflow.md` | `pull_kaggle.sh`, `push_cycle.sh` changed to `.ps1` | Actual file names in `scripts/` |
| `CHANGELOG.md` | Added the "Cycle 2b: change of topic direction" entry and a resolution note for the smoke-test entry | Record the decisions |
| `docs/archive/` (new) | Markdown versions of proposal version 4 and spec version 2 (formulas unchanged), old README | Do not lose the details of the original direction |
| `docs/exploratory_results.md` (new) | Summary of pilot and Stage 1a–1c figures and notes; warns about overly strong draft sentences in the CHANGELOG | Keep the important results in one place |

Not edited: training code (except the default `--delta_f1`), data, results, historical entries in the CHANGELOG (except the added resolution note above).
