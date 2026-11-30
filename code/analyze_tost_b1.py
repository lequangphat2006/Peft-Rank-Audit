"""analyze_tost_b1.py - TOST + rank-effect estimation for PhoBERT (B1).

The README mentioned this script, but the previous submission did not include the file; this is a thin wrapper that calls `ext_analyze_phobert.py`.
By default it analyzes the legacy B1 (4 ranks, 8 seeds). After EXT-1, pass the new CSV:
  python code/analyze_tost_b1.py                                     # legacy B1 (results already published in the README)
  python code/analyze_tost_b1.py results/ext/phobert/B1X_merged.csv results/ext/phobert/phobert_lr_map_v2.json
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext_analyze_phobert as M  # noqa: E402

if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else "results/v4_phobert/B1_final_merged.csv"
    lr = sys.argv[2] if len(sys.argv) > 2 else "results/v4_phobert/phobert_lr_map.json"
    legacy = csv.endswith("B1_final_merged.csv")
    sys.argv = [sys.argv[0], csv, "--lr_map", lr] + (["--ranks", "1", "4", "16", "32", "--first_seeds", "4"] if legacy else [])
    M.main()
