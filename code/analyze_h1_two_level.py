"""analyze_h1_two_level.py - Khoang bootstrap two-level cho H1 (XLM-R, R1, 6 epoch).

Chay tu thu muc goc cua repo (can results/global/logits/*.npz va data/vsfc_sent/{train,test}.csv):

    python code/analyze_h1_two_level.py
    python code/analyze_h1_two_level.py --n_boot 2000 --seed 12345

Hai tap test: day du (1.599 cau) va da loai near-duplicate (cosine >= 0.95, ky vong 60 cau, con 1.539).
Moi tap in 3 khoang 90% (theo Mục H1 trong bai) cho tong hieu ung rank 1->32 tren Macro-F1:
  two-level (lay lai cau test va seed), test-only, seed-only.
Cung chi so cau test duoc ap dung cho moi rank trong mot lan lap (ghep cap); cung chi so seed cho moi rank.
Tong hieu ung = he so doc theo log2(rank) * (log2 32 - log2 1), giong ext_confirmatory.py.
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
            raise FileNotFoundError(f"khong co logits cho rank {r} trong {logits_dir}")
        s_list = [s for s, _ in items]
        if seeds is None:
            seeds = s_list
        elif s_list != seeds:
            raise ValueError(f"tap seed khong dong nhat o rank {r}: {s_list} vs {seeds}")
        arr = []
        for _, f in items:
            z = np.load(f)
            g = z["eval_gold"].astype(int)
            if gold is None:
                gold = g
            elif not np.array_equal(gold, g):
                raise ValueError("nhan gold khac nhau giua cac luot")
            arr.append(z["eval_logits"].argmax(1).astype(np.int8))
        preds[r] = np.stack(arr)  # (S, N)
    return preds, gold, seeds


def macro_f1_batch(P, y, idx):
    """P: (S, N) du doan; tra ve Macro-F1 moi seed tren cac cau idx -> (S,)."""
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
    print("Macro-F1 trung binh theo rank " + str(RANKS) + ": " +
          ", ".join(f"{m:.4f}" for m in o["rank_means"]))
    print(f"Tong hieu ung rank 1->32: {o['point']:+.4f}")
    for k in ("two_level", "test_only", "seed_only"):
        a, b = o[k]["ci90"]
        c, d = o[k]["ci95"]
        inside = (a > -margin) and (b < margin)
        print(f"  {k:10s} CI90 [{a:+.4f}, {b:+.4f}]  CI95 [{c:+.4f}, {d:+.4f}]  "
              f"{'trong' if inside else 'KHONG nam tron trong'} +-{margin}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits_dir", default="results/global/logits")
    ap.add_argument("--data_dir", default="data/vsfc_sent")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--expect_dup", type=int, default=60)
    a = ap.parse_args()

    P, y, seeds = load_preds(a.logits_dir)
    print(f"Da nap logits: {len(seeds)} seed ({seeds[0]}..{seeds[-1]}), {len(y)} cau test, rank {RANKS}")

    full = np.arange(len(y))
    show("Tap day du", run(P, y, full, a.n_boot, a.seed))

    dup = near_dup_indices(a.data_dir)
    print(f"\nNear-duplicate (cosine >= 0.95): {len(dup)} cau (ky vong {a.expect_dup})")
    if len(dup) != a.expect_dup:
        print("  CANH BAO: so cau khac ky vong, kiem tra lai truoc khi dua so vao bai.")
    clean = np.setdiff1d(full, dup)
    show("Tap da loai near-duplicate", run(P, y, clean, a.n_boot, a.seed))


if __name__ == "__main__":
    main()
