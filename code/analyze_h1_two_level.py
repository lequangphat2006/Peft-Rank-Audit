"""analyze_h1_two_level.py - Two-level bootstrap interval for H1 (XLM-R, R1, 6 epochs).

Run from the repo root (requires results/global/logits/*.npz and data/vsfc_sent/{train,test}.csv):

    python code/analyze_h1_two_level.py
    python code/analyze_h1_two_level.py --n_boot 2000 --seed 12345

Two test sets: the full one (1,599 sentences) and the near-duplicate-removed one (cosine >= 0.95, expected 60 sentences, leaving 1,539).
Each set prints three 90% intervals (per Section H1 of the paper) for the total rank 1->32 effect on Macro-F1:
  two-level (resampling test sentences and seeds), test-only, seed-only.
The same test-sentence indices are applied to every rank within an iteration (paired); the same seed indices are used for every rank.
Total effect = slope along log2(rank) * (log2 32 - log2 1), same as ext_confirmatory.py.
"""
import argparse
import glob
import os
import re

import numpy as np

RANKS = [1, 4, 8, 16, 32]


def load_preds(logits_dir):
    preds, gold, seeds = {}, None, None
    for r in RANKS:
        files = glob.glob(f"{logits_dir}/R1__s*_global__L-1__r{r}__e6*.npz")
        items = []
        for f in files:
            s = int(re.search(r"__s(\d+)_", os.path.basename(f)).group(1))
            items.append((s, f))
        items.sort()
        if not items:
            raise FileNotFoundError(f"no logits for rank {r} in {logits_dir}")
        s_list = [s for s, _ in items]
        if seeds is None:
            seeds = s_list
        elif s_list != seeds:
            raise ValueError(f"seed set is not consistent at rank {r}: {s_list} vs {seeds}")
        arr = []
        for _, f in items:
            z = np.load(f)
            g = z["eval_gold"].astype(int)
            if gold is None:
                gold = g
            elif not np.array_equal(gold, g):
                raise ValueError("gold labels differ between runs")
            arr.append(z["eval_logits"].argmax(1).astype(np.int8))
        preds[r] = np.stack(arr)  # (S, N)
    return preds, gold, seeds


def macro_f1_batch(P, y, idx):
    """P: (S, N) predictions; returns the Macro-F1 of each seed on the sentences idx -> (S,)."""
    yy, pp = y[idx], P[:, idx]
    f = []
    for c in range(3):
        tp = ((pp == c) & (yy == c)).sum(1)
        fp = ((pp == c) & (yy != c)).sum(1)
        fn = ((pp != c) & (yy == c)).sum(1)
        f.append(np.where(tp == 0, 0.0, 2 * tp / np.maximum(2 * tp + fp + fn, 1)))
    return np.mean(f, axis=0)


def near_dup_indices(data_dir, thr=0.95):
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    tr = pd.read_csv(os.path.join(data_dir, "train.csv"))
    te = pd.read_csv(os.path.join(data_dir, "test.csv"))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    Xtr = vec.fit_transform(tr["text"].astype(str))
    Xte = vec.transform(te["text"].astype(str))
    ms = np.concatenate([cosine_similarity(Xte[i:i + 200], Xtr).max(1)
                         for i in range(0, Xte.shape[0], 200)])
    return np.where(ms >= thr)[0]


def run(P, y, pool, n_boot, seed):
    x = np.log2(np.asarray(RANKS, float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    span = x.max() - x.min()
    S = P[RANKS[0]].shape[0]

    def total(F, draw=None):  # F: (S, n_rank)
        t = (F @ w) * span
        return float(t[draw].mean() if draw is not None else t.mean())

    def F_of(idx):
        return np.stack([macro_f1_batch(P[r], y, idx) for r in RANKS], axis=1)

    F0 = F_of(pool)
    point = total(F0)
    means = F0.mean(0)
    rng = np.random.default_rng(seed)
    both, test_only, seed_only = [], [], []
    for _ in range(n_boot):
        idx = pool[rng.integers(0, len(pool), len(pool))]
        draw = rng.integers(0, S, S)
        F = F_of(idx)
        both.append(total(F, draw))
        test_only.append(total(F))
        seed_only.append(total(F0, draw))

    def ci(v, lo, hi):
        return np.percentile(v, [lo, hi])

    out = dict(n=len(pool), point=point, rank_means=means)
    for name, v in [("two_level", both), ("test_only", test_only), ("seed_only", seed_only)]:
        out[name] = dict(ci90=ci(v, 5, 95), ci95=ci(v, 2.5, 97.5))
    return out


def show(title, o, margin=0.01):
    print(f"\n=== {title} (n_test = {o['n']}) ===")
    print("Mean Macro-F1 by rank " + str(RANKS) + ": " +
          ", ".join(f"{m:.4f}" for m in o["rank_means"]))
    print(f"Total rank 1->32 effect: {o['point']:+.4f}")
    for k in ("two_level", "test_only", "seed_only"):
        a, b = o[k]["ci90"]
        c, d = o[k]["ci95"]
        inside = (a > -margin) and (b < margin)
        print(f"  {k:10s} CI90 [{a:+.4f}, {b:+.4f}]  CI95 [{c:+.4f}, {d:+.4f}]  "
              f"{'within' if inside else 'NOT fully within'} +-{margin}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits_dir", default="results/global/logits")
    ap.add_argument("--data_dir", default="data/vsfc_sent")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--expect_dup", type=int, default=60)
    a = ap.parse_args()

    P, y, seeds = load_preds(a.logits_dir)
    print(f"Loaded logits: {len(seeds)} seeds ({seeds[0]}..{seeds[-1]}), {len(y)} test sentences, ranks {RANKS}")

    full = np.arange(len(y))
    show("Full set", run(P, y, full, a.n_boot, a.seed))

    dup = near_dup_indices(a.data_dir)
    print(f"\nNear-duplicates (cosine >= 0.95): {len(dup)} sentences (expected {a.expect_dup})")
    if len(dup) != a.expect_dup:
        print("  WARNING: sentence count differs from expectation; check before putting the numbers in the paper.")
    clean = np.setdiff1d(full, dup)
    show("Near-duplicates removed", run(P, y, clean, a.n_boot, a.seed))


if __name__ == "__main__":
    main()
