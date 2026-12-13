"""PCY (Park, Chen & Yu 1995), single process, pure Python.

Pass 1 also hashes EVERY pair in each basket into one of `n_buckets` counters
(memory that A-Priori leaves idle in pass 1).
Between passes, buckets with count >= threshold become a bitmap.
Pass 2 counts pair {i, j} only if i and j are frequent AND its bucket is frequent.
A pair in an infrequent bucket cannot be frequent (its count <= bucket count),
so PCY loses nothing, it just counts fewer candidate pairs.
Levels k >= 3 are identical to A-Priori.
"""
import math
import time
from collections import Counter
from itertools import combinations

import numpy as np

from .common import apriori_levels, frequent_items, min_count, new_stats

_P = 2_147_483_647  # prime multiplier for h(i, j) = (i * P + j) mod n_buckets; must not share factors with n_buckets


def pcy(baskets, s, n_buckets=1_000_003, max_k=None, count_eliminated=True):
    mc = min_count(s, len(baskets))
    stats = new_stats()

    # ---- pass 1: items + hashed pair counts
    buckets = [0] * n_buckets
    counts1 = Counter()
    for b in baskets:
        counts1.update(b)
        for i, j in combinations(b, 2):
            buckets[(i * _P + j) % n_buckets] += 1
    f1 = {i: c for i, c in counts1.items() if c >= mc}
    stats["passes"] = 1
    stats["candidates"][1] = len(counts1)
    freq = {(i,): c for i, c in f1.items()}
    if max_k == 1 or len(f1) < 2:
        return freq, stats

    bitmap = bytearray(1 if c >= mc else 0 for c in buckets)   # 1 byte/bucket here; 1 bit in the textbook
    del buckets
    stats["frequent_buckets"] = int(sum(bitmap))
    stats["n_buckets"] = n_buckets

    # Candidate pairs PCY must count = pairs of frequent items whose bucket is frequent.
    # This is measurement for the report, not algorithm work, so its time is recorded
    # separately and the benchmark subtracts it from PCY's runtime.
    m = len(f1)
    stats["apriori_candidate_pairs"] = math.comb(m, 2)
    if count_eliminated:
        t0 = time.perf_counter()
        fi = np.array(sorted(f1), dtype=np.int64)
        bm = np.frombuffer(bytes(bitmap), dtype=np.uint8)
        n_c = 0
        for a in range(m - 1):                     # row by row keeps memory O(m)
            h = (fi[a] * _P + fi[a + 1:]) % n_buckets
            n_c += int(bm[h].sum())
        stats["candidates"][2] = n_c
        stats["pairs_eliminated_frac"] = 1 - n_c / max(1, math.comb(m, 2))
        stats["analysis_seconds"] = time.perf_counter() - t0

    # ---- pass 2: count only qualifying pairs
    pairs = Counter()
    for b in baskets:
        fb = [i for i in b if i in f1]
        if len(fb) >= 2:
            pairs.update(p for p in combinations(fb, 2) if bitmap[(p[0] * _P + p[1]) % n_buckets])
    stats["passes"] += 1
    stats["pairs_counted"] = len(pairs)
    for p, c in pairs.items():
        if c >= mc:
            freq[p] = c

    apriori_levels(baskets, freq, 3, mc, stats, max_k)
    return freq, stats
