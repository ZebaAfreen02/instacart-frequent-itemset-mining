"""A-Priori (Agrawal & Srikant 1994), single process, pure Python.

Pass 1: count items, keep frequent ones.
Pass 2: count all pairs of frequent items (the expensive pass on grocery data).
Pass k: candidates = size-k sets whose every (k-1)-subset is frequent.
"""
import math
from collections import Counter
from itertools import combinations

from .common import apriori_levels, frequent_items, min_count, new_stats


def apriori(baskets, s, max_k=None):
    """Return ({itemset_tuple: count}, stats). `s` is support as a fraction."""
    mc = min_count(s, len(baskets))
    stats = new_stats()

    counts1, f1 = frequent_items(baskets, mc)
    stats["passes"] = 1
    stats["candidates"][1] = len(counts1)
    freq = {(i,): c for i, c in f1.items()}
    if max_k == 1 or len(f1) < 2:
        return freq, stats

    # Pass 2. Every pair of frequent items is a candidate: C(m, 2) of them,
    # which a classic implementation would hold in a triangular array.
    stats["candidates"][2] = math.comb(len(f1), 2)
    pairs = Counter()
    for b in baskets:
        fb = [i for i in b if i in f1]            # basket stays sorted
        if len(fb) >= 2:
            pairs.update(combinations(fb, 2))
    stats["passes"] += 1
    stats["pairs_counted"] = len(pairs)         # distinct pairs that actually occur
    for p, c in pairs.items():
        if c >= mc:
            freq[p] = c

    apriori_levels(baskets, freq, 3, mc, stats, max_k)
    return freq, stats
