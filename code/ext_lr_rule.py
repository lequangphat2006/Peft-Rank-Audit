"""ext_lr_rule.py - applies the XLM-R LR selection rule EXACTLY to PhoBERT, including the one-step grid extension.

Rule (docs/analysis_plan_v2.0.md sections 5 and 9, entry of 2026-10-17):
  1. Base grid {1e-4, 2e-4, 5e-4, 1e-3}, 3 tuning seeds (400-402), 6 epochs, scored on calibration.
  2. Per rank: the LR with the highest mean calibration Macro-F1; ties within 0.005 -> choose the smaller LR.
  3. If the chosen LR lies on the EDGE of the base grid, add exactly ONE step beyond the edge
     (5e-5 at the lower edge, 2e-3 at the upper edge) with the same 3 seeds; re-select; do NOT extend further.
  4. Crashed runs (calibration F1 < 0.25) are kept in the mean, and the crash rate per (rank, LR) is reported.

Two modes:
  # (a) after the base tuning round: print which ranks need extension and the corresponding commands
  python code/ext_lr_rule.py results/ext/phobert/tune_base.csv --stage base

  # (b) once the extension data are available (merged into one CSV): finalize the LR map
  python code/ext_lr_rule.py results/ext/phobert/tune_all.csv --stage final \
      --out results/ext/phobert/tuning_decision.json --flat_out results/ext/phobert/phobert_lr_map_v2.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_common import read_csv, CRASH_F1  # noqa: E402
from analyze_tuning import pick_best_lr, LR_THRESH  # noqa: E402

BASE_GRID = [1e-4, 2e-4, 5e-4, 1e-3]
EXT_LOW, EXT_HIGH = 5e-5, 2e-3
TUNE_SEEDS = [400, 401, 402]


def _in(x, lst):
    return any(np.isclose(x, y) for y in lst)


def decide(df, f1_col="macro_f1", thresh=LR_THRESH, stage="final"):
    """Returns (decision, needs_ext).

    decision[rank] contains best_lr, second_best_lr, the LR table, crash rate, and the extension flag.
    needs_ext[rank] = 'low' | 'high' when an LR beyond the edge must be run (base stage only).
    """
    d = df[df["config"] == "global"] if "config" in df.columns else df
    decision, needs_ext = {}, {}
    for rank, g in d.groupby("rank"):
        g = g.copy()
        g["crash"] = g[f1_col].astype(float) < CRASH_F1
        by_lr = g.groupby("lr")[f1_col].mean().to_dict()
        nseed = g.groupby("lr")["seed"].nunique().to_dict()
        crash = g.groupby("lr")["crash"].mean().to_dict()

        base_only = {lr: v for lr, v in by_lr.items() if _in(lr, BASE_GRID)}
        best_base, _, _ = pick_best_lr(base_only, thresh)
        edge = None
        if best_base is not None and np.isclose(best_base, min(BASE_GRID)):
            edge = "low"
        elif best_base is not None and np.isclose(best_base, max(BASE_GRID)):
            edge = "high"

        have_ext = {"low": any(np.isclose(lr, EXT_LOW) for lr in by_lr),
                    "high": any(np.isclose(lr, EXT_HIGH) for lr in by_lr)}
        if edge and not have_ext[edge] and stage == "base":
            needs_ext[int(rank)] = edge

        # At the final stage, only consider out-of-grid LRs on the side where the base edge was actually the chosen LR (exactly one step).
        allowed = list(base_only)
        if edge == "low" and have_ext["low"]:
            allowed += [lr for lr in by_lr if np.isclose(lr, EXT_LOW)]
        if edge == "high" and have_ext["high"]:
            allowed += [lr for lr in by_lr if np.isclose(lr, EXT_HIGH)]
        pool = {lr: by_lr[lr] for lr in allowed} if stage == "final" else base_only
        best, second, items = pick_best_lr(pool, thresh)
        edge_after = None
        if stage == "final" and best is not None:
            lo = min(pool); hi = max(pool)
            if np.isclose(best, lo) and edge == "low" and have_ext["low"]:
                edge_after = "low"
            if np.isclose(best, hi) and edge == "high" and have_ext["high"]:
                edge_after = "high"

        decision[int(rank)] = dict(
            best_lr=float(best) if best is not None else None,
            second_best_lr=float(second) if second is not None else None,
            threshold=thresh,
            edge_of_base_grid=edge,
            extended=bool(edge and have_ext[edge] and stage == "final"),
            still_on_edge_after_extension=edge_after,
            table=[dict(lr=float(lr), mean_f1=float(f), n_seeds=int(nseed.get(lr, 0)),
                        crash_rate=float(crash.get(lr, 0.0))) for lr, f in items],
        )
    return decision, needs_ext


def resolve_f1_col(df, f1_col):
    """Guard against selecting LR on the test split: if any row was scored on a file other than
    calibration.csv, the column macro_f1 is test F1 and must not be used; use cal_macro_f1 instead."""
    if "eval_file" in df.columns and (df["eval_file"] != "calibration.csv").any():
        if "cal_macro_f1" not in df.columns:
            raise SystemExit("ERROR: rows are scored on test and there is no cal_macro_f1 column; LR must not be selected on test.")
        if f1_col != "cal_macro_f1":
            print("WARNING: rows are scored on test; automatically using cal_macro_f1 to select LR.")
        return "cal_macro_f1"
    return f1_col


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="tuning CSV (run_pilot.py --eval_file calibration.csv => column macro_f1 = calibration F1)")
    ap.add_argument("--stage", choices=["base", "final", "maps"], default="final",
                    help="maps: read an existing tuning_decision.json (e.g. the XLM-R one) and only emit the flat LR map")
    ap.add_argument("--f1_col", default="macro_f1")
    ap.add_argument("--thresh", type=float, default=LR_THRESH)
    ap.add_argument("--model", default="vinai/phobert-base")
    ap.add_argument("--data_dir", default="<DATA_DIR_PHOBERT>")
    ap.add_argument("--out", default=None)
    ap.add_argument("--flat_out", default=None, help="write {rank: lr} for use with run_pilot.py --lr_map")
    ap.add_argument("--second_out", default=None, help="write {rank: second-best LR} for the robustness branch")
    a = ap.parse_args()

    if a.stage == "maps":
        dec = {int(k): v for k, v in json.load(open(a.csv, encoding="utf-8-sig")).items()}
        _write_maps(dec, a)
        return
    df = read_csv(a.csv)
    seeds = sorted(df["seed"].unique())
    if set(seeds) - set(TUNE_SEEDS):
        print(f"WARNING: seeds in the tuning file {seeds} differ from {TUNE_SEEDS}; tuning seeds must be separate from main-run seeds.")
    a.f1_col = resolve_f1_col(df, a.f1_col)
    dec, needs = decide(df, a.f1_col, a.thresh, a.stage)

    print(f"\n=== LR rule (stage={a.stage}) | {len(df)} runs | seed={seeds} ===")
    for r, d in sorted(dec.items()):
        cells = "  ".join(f"{t['lr']:g}={t['mean_f1']:.4f}(n={t['n_seeds']},crash {t['crash_rate']:.0%})" for t in d["table"])
        print(f"rank {r:>2}: best={d['best_lr']:g} second={d['second_best_lr']:g} edge={d['edge_of_base_grid']} | {cells}")
        if d["still_on_edge_after_extension"]:
            print(f"        NOTE: after the one-step extension the LR still lies on the edge ({d['still_on_edge_after_extension']}); "
                  f"per the rule do NOT extend further; record in the limitations.")
    bad = [(r, t["lr"], t["n_seeds"]) for r, d in dec.items() for t in d["table"] if t["n_seeds"] < len(TUNE_SEEDS)]
    if bad:
        print("WARNING missing seeds:", bad)

    if a.stage == "base":
        if not needs:
            print("\nNo rank needs grid extension. You can run `--stage final` right away on the same CSV.")
        for side, lr in (("low", EXT_LOW), ("high", EXT_HIGH)):
            rk = [r for r, s in sorted(needs.items()) if s == side]
            if rk:
                print(f"\nNeed to extend the {side} edge (LR {lr:g}) for rank {rk}. Command:")
                print(f"python code/run_pilot.py --data_dir {a.data_dir} --model {a.model} "
                      f"--out results/ext/phobert/tune_ext_{side}.csv --cell TUNE_PHO --sweep_global "
                      f"--ranks {' '.join(map(str, rk))} --lr_list {lr:g} --epochs_list 6 "
                      f"--seeds 400 401 402 --precision fp16 --eval_file calibration.csv")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(dec, open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"\nSaved {a.out}")
    if a.stage == "final":
        _write_maps(dec, a)


def _write_maps(dec, a):
    miss = [r for r in (1, 4, 8, 16, 32) if r not in dec or dec[r]["best_lr"] is None]
    if miss:
        raise SystemExit(f"LR map is missing rank {miss}: run_pilot.py will SILENTLY SKIP these ranks!")
    for path, key in ((a.flat_out, "best_lr"), (a.second_out, "second_best_lr")):
        if not path:
            continue
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        json.dump({str(r): d[key] for r, d in sorted(dec.items())}, open(path, "w"), indent=1)
        print(f"Saved flat LR map ({key}) -> {path}")


if __name__ == "__main__":
    main()
