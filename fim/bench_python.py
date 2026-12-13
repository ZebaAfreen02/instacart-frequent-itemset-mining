"""Tier A benchmark: Apriori vs PCY vs FP-Growth, all pure Python, single core.

Fairness rules (reviewer correction on Python-vs-Spark):
  * same language, same basket representation, same threshold code;
  * data loading is NOT timed;
  * peak memory is measured in a separate run with tracemalloc (which slows code
    down), then runtime is the MEDIAN of `--reps` untimed-by-tracemalloc runs;
  * outputs are compared to a reference algorithm on every configuration.

Usage:
  python -m fim.bench_python --cache cache --level product --supports 0.01,0.005,0.001,0.0005
"""
import argparse
import gc
import json
import os
import pickle
import statistics
import time
import tracemalloc

import pandas as pd

from .apriori import apriori
from .common import min_count
from .data import load_baskets
from .fpgrowth import fpgrowth
from .pcy import pcy

ALGOS = {"apriori": apriori, "pcy": pcy, "fpgrowth": fpgrowth}


def run_once(fn, baskets, s, measure_memory=False, **kw):
    gc.collect()
    if measure_memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    freq, stats = fn(baskets, s, **kw)
    elapsed = time.perf_counter() - t0 - stats.get("analysis_seconds", 0.0)
    peak = None
    if measure_memory:
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    return freq, stats, elapsed, peak


def by_size(freq):
    out = {}
    for t in freq:
        out[len(t)] = out.get(len(t), 0) + 1
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--level", default="product", choices=["product", "aisle"])
    ap.add_argument("--supports", default="0.01,0.005,0.001,0.0005")
    ap.add_argument("--algos", default="apriori,pcy,fpgrowth")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-buckets", type=int, default=1_000_003)
    ap.add_argument("--budget", type=float, default=900,
                    help="seconds; if one run is slower than this, do 1 rep instead of --reps")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "itemsets"), exist_ok=True)
    baskets = load_baskets(a.cache, a.level)
    n = len(baskets)
    print(f"[{a.level}] {n:,} baskets loaded")
    rows = []
    for s in [float(x) for x in a.supports.split(",")]:
        reference = None
        for name in a.algos.split(","):
            kw = {"n_buckets": a.n_buckets} if name == "pcy" else {}
            # run 1: memory (also serves as warm-up)
            freq, stats, t_mem, peak = run_once(ALGOS[name], baskets, s, measure_memory=True, **kw)
            reps = a.reps if t_mem / 2 < a.budget else 1          # tracemalloc roughly doubles runtime
            times = [run_once(ALGOS[name], baskets, s, **kw)[2] for _ in range(reps)]
            if reference is None:
                reference = freq
            with open(os.path.join(a.out, "itemsets", f"{a.level}_s{s}_{name}.pkl"), "wb") as f:
                pickle.dump(freq, f)
            row = {
                "tier": "A-python-1core", "algo": name, "level": a.level, "support": s,
                "min_count": min_count(s, n), "n_baskets": n,
                "time_median_s": statistics.median(times), "times_s": json.dumps([round(t, 3) for t in times]),
                "peak_mem_mb": round(peak, 1), "n_frequent": len(freq),
                "frequent_by_k": json.dumps(by_size(freq)), "passes": stats["passes"],
                "candidates_by_k": json.dumps(stats["candidates"]),
                "pairs_counted": stats.get("pairs_counted"),
                "pcy_pairs_eliminated_frac": stats.get("pairs_eliminated_frac"),
                "pcy_frequent_buckets": stats.get("frequent_buckets"),
                "fp_tree_nodes": stats.get("tree_nodes"),
                # implementation-independent pass-2 memory (MMDS textbook model):
                # A-Priori triangular array = 4 B per candidate pair;
                # PCY = 12 B per surviving pair (i, j, count) + 1 bit per bucket
                "theory_pass2_bytes": (4 * stats["candidates"].get(2, 0) if name == "apriori" else
                                       12 * stats["candidates"].get(2, 0) + a.n_buckets / 8 if name == "pcy"
                                       else None),
                "matches_reference": freq == reference,
            }
            rows.append(row)
            print(f"  s={s:<7} {name:9s} {row['time_median_s']:8.2f}s  {row['peak_mem_mb']:8.1f} MB  "
                  f"{len(freq):6d} itemsets  passes={stats['passes']}  match={row['matches_reference']}")
    out = os.path.join(a.out, f"tierA_{a.level}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
