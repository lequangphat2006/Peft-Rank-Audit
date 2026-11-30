"""Select the LR per rank from tuning results (calibration only).

Rule (docs/analysis_plan_v2.md section 5):
- For each rank, choose the LR with the highest mean calibration Macro-F1 (mean over 3 seeds).
- Tie threshold: 0.005. On a tie, choose the smaller LR.
- Second-best LR: the LR whose value differs from the chosen LR and has the second-highest mean F1 (even when tied).

Input : CSV from run_pilot.py with --eval_file calibration.csv (column macro_f1 = cal F1)
Output: results/tuning/tuning_decision.json + printed table

Usage:
  python code/analyze_tuning.py results/tuning/tuning.csv --out results/tuning/tuning_decision.json
"""
import argparse, json, os
import numpy as np
import pandas as pd

LR_THRESH = 0.005


def pick_best_lr(f1_by_lr, thresh=LR_THRESH):
    """f1_by_lr: dict {lr: mean_f1}. Returns (best_lr, second_best_lr, sorted_list in descending order)."""
    items = sorted(f1_by_lr.items(), key=lambda kv: kv[1], reverse=True)
    if not items:
        return None, None, []
    top_f1 = items[0][1]
    # Set of candidates within the tie threshold of the top
    ties = [lr for lr, f1 in items if top_f1 - f1 < thresh]
    best_lr = min(ties)  # on a tie, choose the smaller LR
    others = [(lr, f1) for lr, f1 in items if lr != best_lr]
    second_best_lr = others[0][0] if others else None
    return best_lr, second_best_lr, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--f1_col", default="macro_f1",
                    help="column used to select the LR. Default macro_f1 because --eval_file calibration.csv. "
                         "If tuning was run with --eval_file test.csv --cal_file calibration.csv, "
                         "use --f1_col cal_macro_f1.")
    ap.add_argument("--out", default="results/tuning/tuning_decision.json")
    ap.add_argument("--thresh", type=float, default=LR_THRESH)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    # Drop baseline/non-global rows if present
    if "config" in df.columns:
        df = df[df["config"] == "global"].copy()

    print(f"Loaded {len(df)} runs | ranks={sorted(df['rank'].unique())} "
          f"| lrs={sorted(df['lr'].unique())} | seeds={sorted(df['seed'].unique())}")
    assert a.f1_col in df.columns, f"column {a.f1_col} not found. Available: {list(df.columns)}"

    decision = {}
    for rank, g in df.groupby("rank"):
        f1_by_lr = g.groupby("lr")[a.f1_col].mean().to_dict()
        n_seeds_by_lr = g.groupby("lr")["seed"].nunique().to_dict()
        best, second, sorted_items = pick_best_lr(f1_by_lr, a.thresh)
        decision[int(rank)] = {
            "best_lr": float(best) if best is not None else None,
            "second_best_lr": float(second) if second is not None else None,
            "threshold": a.thresh,
            "table": [{"lr": float(lr),
                       "mean_f1": float(f1),
                       "n_seeds": int(n_seeds_by_lr.get(lr, 0))}
                      for lr, f1 in sorted_items],
        }

    print("\n=== LR selection by rank (mean Macro-F1 on calibration) ===")
    print(f"{'rank':>5} | {'best_lr':>10} | {'second_best_lr':>15} | all (lr=mean_f1, n_seeds)")
    print("-" * 100)
    for rank, d in decision.items():
        alls = "  ".join(f"{t['lr']:g}={t['mean_f1']:.4f}(n={t['n_seeds']})" for t in d["table"])
        sb = f"{d['second_best_lr']:g}" if d["second_best_lr"] is not None else "-"
        print(f"{rank:>5} | {d['best_lr']:>10g} | {sb:>15} | {alls}")

    # Warn if seeds are missing
    warn = False
    for rank, d in decision.items():
        for t in d["table"]:
            if t["n_seeds"] < 3:
                print(f"WARNING: rank={rank}, lr={t['lr']:g}, only {t['n_seeds']} seeds (expected 3)")
                warn = True
    if not warn:
        print("\nOK: every (rank, lr) has all 3 seeds.")

    # Gate A: does the optimal LR shift with rank?
    best_lrs = {d["best_lr"] for d in decision.values()}
    print()
    if len(best_lrs) > 1:
        print(f"=== Gate A: optimal LR DIFFERS across ranks ({sorted(best_lrs)}) "
              f"-> use per-rank LR for Phase 2 (LR per rank).")
    else:
        print(f"=== Gate A: optimal LR is the SAME ({sorted(best_lrs)[0]:g}) "
              f"-> a shared LR can be used.")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(decision, open(a.out, "w"), indent=1)
    print(f"\nSaved: {a.out}")


# --- UTF-8 stdout/stderr (Windows cp1252 fix; idempotent on Linux) ---
import sys as _sys
try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass
# --- end fix ---

if __name__ == "__main__":
    main()