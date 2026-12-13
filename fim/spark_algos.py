"""Tier B: Spark (local mode). SON with our Apriori inside each partition, and
Spark MLlib's FP-Growth (PFP, Li et al. 2008).

SON (Savasere, Omiecinski & Navathe 1995) as two MapReduce rounds:
  Round 1 (map):    each of the p partitions mines ITSELF with Apriori at the
                    SAME fractional support s, i.e. count >= s * |partition|.
                    Emit every locally frequent itemset.  (reduce: distinct)
  Round 2 (map):    broadcast the union of local results (the candidates); each
                    partition counts them over its baskets.
          (reduce): sum the counts, keep those with count >= s * N.

Why s and not s/p (reviewer correction): s is already a FRACTION. If an itemset
had count < s*|P_i| in every partition, summing gives count < s*N, so it is not
globally frequent. Hence every globally frequent itemset is locally frequent
somewhere: no false negatives. Using s/p would only add false positives.
"""
import os
import sys
import time
from collections import Counter
from operator import add

from .apriori import apriori
from .common import count_candidates, min_count

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def spark_session(cores="*", driver_memory="6g"):
    """Local Spark session. PYTHONPATH is set so Python workers can import `fim`."""
    os.environ["PYTHONPATH"] = _ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master(f"local[{cores}]")
             .appName("instacart-fim")
             .config("spark.driver.memory", driver_memory)
             .config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def make_rdd(sc, baskets, p):
    """Distribute baskets into p partitions and CACHE them, so data loading and
    serialisation are excluded from algorithm timings."""
    rdd = sc.parallelize(baskets, p).cache()
    rdd.count()  # materialise
    return rdd


def spark_overhead(sc, p, reps=3):
    """Fixed cost of launching Spark jobs on p partitions (two trivial jobs,
    matching SON's two rounds). Report it next to SON/MLlib runtimes."""
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        sc.parallelize(range(p), p).map(lambda x: x).count()
        sc.parallelize(range(p), p).map(lambda x: x).count()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def son(sc, rdd, s, max_k=None):
    """rdd: cached RDD of sorted basket tuples. Returns (freq dict, stats)."""
    n_total = rdd.count()
    mc_global = min_count(s, n_total)

    def local_mine(it):
        chunk = list(it)
        if not chunk:
            return []
        # Apriori computes its own threshold ceil(s * len(chunk)): the SAME fraction s
        freq, _ = apriori(chunk, s, max_k=max_k)
        return [(len(chunk), list(freq))]

    t0 = time.perf_counter()
    local = rdd.mapPartitions(local_mine).collect()          # round 1
    t_round1 = time.perf_counter() - t0
    cands = set()
    for _, itemsets in local:
        cands.update(itemsets)
    by_k = {}
    for c in cands:
        by_k.setdefault(len(c), set()).add(c)
    bc = sc.broadcast(by_k)

    def count_local(it):
        chunk = list(it)
        out = Counter()
        for k, ck in bc.value.items():
            if k == 1:
                for b in chunk:
                    out.update((i,) for i in b if (i,) in ck)
            else:
                out.update(count_candidates(chunk, ck, k))
        return list(out.items())

    t1 = time.perf_counter()
    freq = dict(rdd.mapPartitions(count_local).reduceByKey(add)
                .filter(lambda kv: kv[1] >= mc_global).collect())  # round 2
    t_round2 = time.perf_counter() - t1
    bc.unpersist()
    stats = {
        "passes": 2,
        "partitions": rdd.getNumPartitions(),
        "partition_sizes": [n for n, _ in local],
        "candidates_total": len(cands),
        "false_positives": len(cands) - len(freq),
        "candidates": {k: len(v) for k, v in sorted(by_k.items())},
        "round1_seconds": t_round1,
        "round2_seconds": t_round2,
    }
    return freq, stats


def mllib_fpgrowth(spark, rdd, s, max_k=None):
    """Spark MLlib FP-Growth (JVM). MLlib uses minCount = ceil(minSupport * N) in
    floating point, so we pass a support that maps EXACTLY to our min_count."""
    from pyspark.ml.fpm import FPGrowth
    from pyspark.sql import Row
    n = rdd.count()
    mc = min_count(s, n)
    s_exact = (mc - 0.5) / n                       # ceil(s_exact * n) == mc, no float surprises
    df = spark.createDataFrame(rdd.map(lambda b: Row(items=list(b)))).cache()
    df.count()
    t0 = time.perf_counter()
    model = FPGrowth(itemsCol="items", minSupport=s_exact, minConfidence=1.0,
                     numPartitions=rdd.getNumPartitions()).fit(df)
    rows = model.freqItemsets.collect()
    elapsed = time.perf_counter() - t0
    df.unpersist()
    freq = {tuple(sorted(r["items"])): int(r["freq"]) for r in rows}
    if max_k is not None:
        freq = {k: v for k, v in freq.items() if len(k) <= max_k}
    return freq, {"passes": 2, "seconds": elapsed}
