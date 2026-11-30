"""ext_preflight.py - checks BEFORE spending GPU hours on EXT-1.

Catches silent errors that have occurred or could occur:
  [1] LR map missing a rank  -> run_pilot.py skips that rank without reporting an error (PhoBERT's rank 8!).
  [2] Tuning seeds overlapping the main-run seeds (the old V4 used 300-302 for both).
  [3] PhoBERT data: all 3 files present, correct row counts, labels in {0,1,2}, text word-segmented (contains '_').
  [4] PhoBERT test labels match XLM-R test labels line by line -> paired bootstrap over test samples is valid.
  [5] (optional) Fraction of sentences truncated at max_len for each tokenizer (needs HuggingFace network access).
  [6] Library versions compared with those used for R1.
  [7] (optional) run_pilot.py --dry_run: number of runs and number already done (needs torch).

Example:
  python code/ext_preflight.py --lr_map results/ext/phobert/phobert_lr_map_v2.json \
      --data_phobert /kaggle/input/peft-data/vsfc_sent_phobert --data_xlmr /kaggle/input/peft-data/vsfc_sent \
      --final_seeds 300-315 --tune_seeds 400-402 --tok_stats --dry_run_out results/ext/phobert/B1_ext_gpu0.csv
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_common import read_csv, load_lr_map  # noqa: E402
from ext_merge import parse_seeds  # noqa: E402

EXPECT_ROWS = {"train.csv": 12780, "calibration.csv": 1598, "test.csv": 1599}
PINS = {"peft": "0.21.2", "transformers": "5.16.1"}

_fail = 0


def ok(msg):
    print(f"  [OK]   {msg}")


def warn(msg):
    print(f"  [NOTE] {msg}")


def bad(msg):
    global _fail
    _fail += 1
    print(f"  [ERROR]  {msg}")


def check_lr_map(path, ranks):
    print("[1] LR map")
    m = load_lr_map(path)
    miss = [r for r in ranks if r not in m]
    if miss:
        bad(f"LR map is missing rank {miss} - run_pilot.py will SILENTLY SKIP these ranks")
    else:
        ok("LR map covers all ranks: " + ", ".join(f"{r}->{m[r]:g}" for r in ranks))
    extra = [r for r in m if r not in ranks]
    if extra:
        warn(f"LR map has extra rank(s) {extra} (harmless, they will not be used)")
    return m


def check_seeds(final, tune):
    print("[2] Seed")
    inter = sorted(set(final) & set(tune))
    if inter:
        bad(f"tuning seeds overlap main-run seeds: {inter}")
    else:
        ok(f"tuning seeds {tune[0]}..{tune[-1]} are separate from main-run seeds {final[0]}..{final[-1]} ({len(final)} seeds)")
    if len(final) != 16:
        warn(f"number of main-run seeds = {len(final)} (the instructor suggested 16)")


def seg_fraction(texts):
    return float(np.mean([("_" in str(t)) for t in texts]))


def check_data(dp, dx):
    print("[3] Data")
    tests = {}
    for tag, d in (("PhoBERT", dp), ("XLM-R", dx)):
        if not d:
            continue
        for fn, n in EXPECT_ROWS.items():
            p = os.path.join(d, fn)
            if not os.path.exists(p):
                bad(f"{tag}: missing {p}")
                continue
            df = read_csv(p)
            if list(df.columns[:2]) != ["text", "label"]:
                bad(f"{tag}/{fn}: columns {list(df.columns)} (need text,label)")
                continue
            if len(df) != n:
                bad(f"{tag}/{fn}: {len(df)} rows (expected {n})")
            if not set(df["label"].unique()) <= {0, 1, 2}:
                bad(f"{tag}/{fn}: unexpected labels {sorted(df['label'].unique())}")
            if fn == "test.csv":
                tests[tag] = df
            if tag == "PhoBERT" and fn == "train.csv":
                f = seg_fraction(df["text"].head(2000))
                (ok if f > 0.5 else bad)(f"PhoBERT: {f:.0%} of sentences contain '_' (word-segmented text?)")
            if tag == "XLM-R" and fn == "train.csv":
                f = seg_fraction(df["text"].head(2000))
                (ok if f < 0.2 else warn)(f"XLM-R: {f:.0%} of sentences contain '_' (should be unsegmented text)")
    print("[4] Test labels match between the two models (condition for the paired bootstrap)")
    if len(tests) == 2:
        a, b = tests["PhoBERT"]["label"].to_numpy(), tests["XLM-R"]["label"].to_numpy()
        if len(a) == len(b) and (a == b).all():
            ok(f"test labels match line by line ({len(a)} samples)")
        else:
            bad("test labels DIFFER between the two directories -> cannot pair over test samples")
    else:
        warn("skipped: need both --data_phobert and --data_xlmr")


def check_tokens(dp, dx, max_len=128):
    print("[5] Truncation rate at max_len")
    try:
        from transformers import AutoTokenizer
        for tag, d, name in (("PhoBERT", dp, "vinai/phobert-base"), ("XLM-R", dx, "FacebookAI/xlm-roberta-base")):
            if not d:
                continue
            tok = AutoTokenizer.from_pretrained(name)
            texts = read_csv(os.path.join(d, "train.csv"))["text"].astype(str).tolist()
            L = np.array([len(x) for x in tok(texts, truncation=False)["input_ids"]])
            print(f"      {tag}: median token length {np.median(L):.0f}, p95 {np.percentile(L, 95):.0f}, "
                  f"fraction > {max_len}: {np.mean(L > max_len):.2%}")
    except Exception as e:  # noqa: BLE001
        warn(f"could not load tokenizer ({type(e).__name__}); skipping this check")


def check_versions():
    print("[6] Library versions")
    try:
        import peft, transformers, torch
        have = {"peft": peft.__version__, "transformers": transformers.__version__}
        for k, v in PINS.items():
            (ok if have[k] == v else warn)(f"{k} {have[k]} (R1 used {v})")
        print(f"      torch {torch.__version__}")
    except Exception as e:  # noqa: BLE001
        warn(f"could not import libraries ({type(e).__name__}); skipping")


def dry_run(args_out, data_phobert, lr_map, seeds, ranks, model, tune=False):
    print("[7] run_pilot.py --dry_run")
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "run_pilot.py"), "--data_dir", data_phobert or ".", "--model", model,
           "--out", args_out, "--cell", "B1X", "--sweep_global", "--ranks", *map(str, ranks),
           "--epochs_list", "6", "--seeds", *map(str, seeds), "--lr_map", lr_map, "--precision", "fp16", "--dry_run"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        m = re.search(r"(\d+) jobs in this shard, (\d+) already done, (\d+) to run", r.stdout)
        if not m:
            warn("could not read the dry_run result: " + (r.stderr.strip().splitlines() or ["?"])[-1])
            return
        n, done, todo = map(int, m.groups())
        want = len(ranks) * len(seeds)
        (ok if n == want else bad)(f"{n} runs in the list (expected {want}); {done} done, {todo} remaining")
    except Exception as e:  # noqa: BLE001
        warn(f"could not run dry_run ({type(e).__name__})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lr_map", required=True)
    ap.add_argument("--ranks", type=int, nargs="*", default=[1, 4, 8, 16, 32])
    ap.add_argument("--final_seeds", nargs="*", default=["300-315"])
    ap.add_argument("--tune_seeds", nargs="*", default=["400-402"])
    ap.add_argument("--data_phobert", default=None)
    ap.add_argument("--data_xlmr", default=None)
    ap.add_argument("--tok_stats", action="store_true")
    ap.add_argument("--dry_run_out", default=None)
    ap.add_argument("--model", default="vinai/phobert-base")
    a = ap.parse_args()

    final, tune = parse_seeds(a.final_seeds), parse_seeds(a.tune_seeds)
    check_lr_map(a.lr_map, a.ranks)
    check_seeds(final, tune)
    if a.data_phobert or a.data_xlmr:
        check_data(a.data_phobert, a.data_xlmr)
        if a.tok_stats:
            check_tokens(a.data_phobert, a.data_xlmr)
    check_versions()
    if a.dry_run_out:
        dry_run(a.dry_run_out, a.data_phobert, a.lr_map, final, a.ranks, a.model)
    print(f"\nResult: {_fail} error(s)")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
