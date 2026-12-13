"""Correctness: every algorithm must return exactly the brute-force answer.
Run:  python -m pytest -q tests      (or)      python tests/test_correctness.py
"""
import os
import random
import sys
from collections import Counter
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fim.apriori import apriori                 # noqa: E402
from fim.common import min_count                # noqa: E402
from fim.fpgrowth import fpgrowth               # noqa: E402
from fim.pcy import pcy                         # noqa: E402


def brute_force(baskets, s):
    mc = min_count(s, len(baskets))
    counts = Counter()
    for b in baskets:
        for k in range(1, len(b) + 1):
            counts.update(combinations(b, k))
    return {t: c for t, c in counts.items() if c >= mc}


def random_baskets(n, n_items, seed):
    rng = random.Random(seed)
    w = [1 / (i + 1) for i in range(n_items)]               # skewed popularity
    out = []
    for _ in range(n):
        size = rng.randint(1, 7)
        out.append(tuple(sorted(set(rng.choices(range(n_items), weights=w, k=size)))))
    return out


def test_python_algorithms_match_brute_force():
    for seed in range(5):
        baskets = random_baskets(400, 25, seed)
        for s in (0.02, 0.05, 0.1):
            truth = brute_force(baskets, s)
            assert apriori(baskets, s)[0] == truth, ("apriori", seed, s)
            assert pcy(baskets, s, n_buckets=101)[0] == truth, ("pcy", seed, s)   # tiny table -> many collisions
            assert fpgrowth(baskets, s)[0] == truth, ("fpgrowth", seed, s)


def test_threshold_float_noise():
    assert min_count(0.001, 20000) == 20       # 0.001*20000 = 20.000000000000004 in floating point
    assert min_count(0.005, 3) == 1




def test_spark_algorithms_match_python():
    """Slower (starts Spark). SON must match Apriori for any number of partitions."""
    from fim.spark_algos import make_rdd, mllib_fpgrowth, son, spark_session
    spark = spark_session(cores=2)
    sc = spark.sparkContext
    baskets = random_baskets(600, 30, 7)
    for s in (0.03, 0.08):
        truth = apriori(baskets, s)[0]
        for p in (1, 3, 8):
            rdd = make_rdd(sc, baskets, p)
            got, st = son(sc, rdd, s)
            assert got == truth, ("son", s, p)
            assert st["false_positives"] >= 0
            assert mllib_fpgrowth(spark, rdd, s)[0] == truth, ("mllib", s, p)
            rdd.unpersist()
    spark.stop()


if __name__ == "__main__":
    test_python_algorithms_match_brute_force()
    test_threshold_float_noise()
    print("python algorithms: OK")
    test_spark_algorithms_match_python()
    print("spark algorithms: OK")
