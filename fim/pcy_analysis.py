"""PCY analysis from the proposal: what fraction of candidate pairs does the
bucket bitmap eliminate, as the number of buckets varies?

MMDS rule of thumb to discuss in the report: A-Priori can store pair counts in a
triangular array (4 bytes per candidate pair), while PCY must store counts as
(i, j, count) triples (12 bytes). So PCY only SAVES MEMORY in pass 2 if the
bitmap eliminates more than 2/3 of the candidate pairs.

Usage:  python -m fim.pcy_analysis --cache cache --level product --support 0.001
"""
import argparse
import os
import time

import pandas as pd

from .data import load_baskets
from .pcy import pcy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--level", default="product")
    ap.add_argument("--support", type=float, default=0.001)
    ap.add_argument("--buckets", default="1009,10007,100003,1000003,10000019")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    baskets = load_baskets(a.cache, a.level)
    rows = []
    for nb in [int(x) for x in a.buckets.split(",")]:
        t0 = time.perf_counter()
        freq, st = pcy(baskets, a.support, n_buckets=nb)
        el = time.perf_counter() - t0 - st.get("analysis_seconds", 0)
        rows.append({"level": a.level, "support": a.support, "n_buckets": nb,
                     "frequent_buckets_frac": st.get("frequent_buckets", 0) / nb,
                     "apriori_candidate_pairs": st.get("apriori_candidate_pairs"),
                     "pcy_candidate_pairs": st["candidates"].get(2),
                     "pairs_eliminated_frac": st.get("pairs_eliminated_frac"),
                     "beats_triangular_memory": (st.get("pairs_eliminated_frac") or 0) > 2 / 3,
                     "pairs_counted": st.get("pairs_counted"), "time_s": el, "n_frequent": len(freq)})
        r = rows[-1]
        print(f"buckets={nb:>10,}  eliminated={r['pairs_eliminated_frac']:.3f}  "
              f"frequent buckets={r['frequent_buckets_frac']:.3f}  time={el:.1f}s")
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"pcy_buckets_{a.level}_s{a.support}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
