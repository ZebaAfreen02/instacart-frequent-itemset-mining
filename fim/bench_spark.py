"""Tier B benchmark: SON vs Spark MLlib FP-Growth, Spark local mode, all cores.

Fairness rules (reviewer correction on Python-vs-Spark):
  * Tier B results are compared WITH EACH OTHER, not with Tier A wall-clock times;
  * baskets are distributed and cached before timing (no loading/serialisation timed);
  * one untimed warm-up run per configuration (JVM JIT, Python worker start-up);
  * Spark's fixed job overhead is measured and reported in its own column;
  * SON with p=1 runs the exact Tier-A Apriori code inside one Spark task, so
    (SON p=1) - (Tier-A Apriori) isolates the cost of Spark itself;
  * SON's inner miner is Python while MLlib is JVM code: when comparing them, rely
    first on implementation-independent columns (passes, candidates, false positives).

Usage:
  python -m fim.bench_spark --cache cache --level product --supports 0.01,0.005,0.001 --partitions 1,2,4,8,16,32
"""
import argparse
import json
import os
import pickle
import statistics
import time

import pandas as pd

from .common import min_count
from .data import load_baskets
from .spark_algos import make_rdd, mllib_fpgrowth, son, spark_overhead, spark_session


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--level", default="product", choices=["product", "aisle"])
    ap.add_argument("--supports", default="0.01,0.005,0.001,0.0005")
    ap.add_argument("--partitions", default="1,2,4,8,16,32")
    ap.add_argument("--algos", default="son,mllib")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cores", default="*")
    ap.add_argument("--driver-memory", default="6g")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "itemsets"), exist_ok=True)
    baskets = load_baskets(a.cache, a.level)
    n = len(baskets)
    spark = spark_session(a.cores, a.driver_memory)
    sc = spark.sparkContext
    cores = sc.defaultParallelism
    print(f"[{a.level}] {n:,} baskets, Spark local mode with {cores} cores")
    supports = [float(x) for x in a.supports.split(",")]
    rows = []
    failed = {}            # algo -> highest support at which it failed; lower supports are skipped
    out = os.path.join(a.out, f"tierB_{a.level}.csv")

    def save(rs):
        pd.DataFrame(rs).to_csv(out, index=False)

    for p in [int(x) for x in a.partitions.split(",")]:
        rdd = make_rdd(sc, baskets, p)
        overhead = spark_overhead(sc, p)
        for s in supports:
            for name in a.algos.split(","):
                if name == "mllib" and p == 1 and len(a.partitions.split(",")) > 1:
                    continue                      # p=1 exists to isolate Spark overhead for SON
                if name in failed and s <= failed[name]:
                    print(f"  p={p:<3} s={s:<7} {name:6s} skipped (failed earlier at s={failed[name]})")
                    continue
                fn = (lambda: son(sc, rdd, s)) if name == "son" else (lambda: mllib_fpgrowth(spark, rdd, s))
                try:
                    fn()                                                # warm-up, untimed
                    times, freq, stats = [], None, None
                    for _ in range(a.reps):
                        t0 = time.perf_counter()
                        freq, stats = fn()
                        times.append(time.perf_counter() - t0)
                except Exception as e:                                  # e.g. Spark out of memory
                    failed[name] = max(failed.get(name, 0), s)
                    msg = str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__
                    print(f"  p={p:<3} s={s:<7} {name:6s} FAILED: {msg}")
                    rows.append({"tier": f"B-spark-local{cores}", "algo": name, "level": a.level,
                                 "support": s, "partitions": p, "cores": cores, "error": msg})
                    save(rows)
                    continue
                with open(os.path.join(a.out, "itemsets", f"{a.level}_s{s}_{name}_p{p}.pkl"), "wb") as f:
                    pickle.dump(freq, f)
                row = {
                    "tier": f"B-spark-local{cores}", "algo": name, "level": a.level, "support": s,
                    "partitions": p, "cores": cores, "min_count": min_count(s, n), "n_baskets": n,
                    "time_median_s": statistics.median(times),
                    "times_s": json.dumps([round(t, 3) for t in times]),
                    "spark_overhead_s": round(overhead, 3),
                    "n_frequent": len(freq), "passes": stats["passes"],
                    "candidates_by_k": json.dumps(stats.get("candidates", {})),
                    "son_candidates_total": stats.get("candidates_total"),
                    "son_false_positives": stats.get("false_positives"),
                    "son_round1_s": stats.get("round1_seconds"),
                    "son_round2_s": stats.get("round2_seconds"),
                    "son_partition_sizes": json.dumps(stats.get("partition_sizes")) if name == "son" else None,
                }
                rows.append(row)
                fp = f"FP={row['son_false_positives']}" if name == "son" else ""
                print(f"  p={p:<3} s={s:<7} {name:6s} {row['time_median_s']:8.2f}s "
                      f"(overhead {overhead:.2f}s) {len(freq):6d} itemsets {fp}")
                save(rows)                                      # save after every configuration
        rdd.unpersist()
    spark.stop()
    print("wrote", out)


if __name__ == "__main__":
    main()
