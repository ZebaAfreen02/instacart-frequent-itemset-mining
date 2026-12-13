"""Pieces shared by every algorithm, so they differ ONLY in the part that the
algorithm itself changes. This is what makes the comparison "controlled".

Threshold convention (used everywhere, including SON's chunks and Spark MLlib):
    support s is a FRACTION of baskets, and an itemset is frequent in a
    collection of n baskets iff   count >= s * n,
    i.e. count >= min_count(s, n) = ceil(s * n).
"""
import math
from collections import Counter
from itertools import combinations


def min_count(s, n):
    """Smallest integer count c with c >= s*n. round() guards against float noise
    such as 0.001 * 20000 = 20.000000000000004, which would otherwise give 21."""
    return max(1, math.ceil(round(s * n, 9)))


def frequent_items(baskets, mc):
    """Pass 1 of every algorithm: count single items."""
    counts = Counter()
    for b in baskets:
        counts.update(b)
    return counts, {i: c for i, c in counts.items() if c >= mc}


def generate_candidates(freq_prev, k):
    """Apriori candidate generation: join two frequent (k-1)-itemsets that share
    their first k-2 items, then PRUNE any candidate with an infrequent subset
    (monotonicity: every subset of a frequent itemset is frequent)."""
    prev = sorted(freq_prev)
    prev_set = set(prev)
    by_prefix = {}
    for t in prev:
        by_prefix.setdefault(t[:-1], []).append(t[-1])
    cands = set()
    for prefix, lasts in by_prefix.items():
        for a, b in combinations(lasts, 2):            # lasts is sorted, so a < b
            c = prefix + (a, b)
            if all(c[:i] + c[i + 1:] in prev_set for i in range(k - 2)):  # the 2 join parents are known frequent
                cands.add(c)
    return cands


def count_candidates(baskets, cands, k):
    """Count how many baskets contain each size-k candidate. For each basket we
    enumerate its k-subsets (after dropping items that appear in no candidate),
    unless that would be more work than checking every candidate directly."""
    counts = Counter()
    if not cands:
        return counts
    useful = {i for c in cands for i in c}
    cand_list = list(cands)
    for b in baskets:
        fb = [i for i in b if i in useful]
        if len(fb) < k:
            continue
        if math.comb(len(fb), k) <= len(cand_list):
            counts.update(c for c in combinations(fb, k) if c in cands)
        else:
            s = set(fb)
            counts.update(c for c in cand_list if s.issuperset(c))
    return counts


def apriori_levels(baskets, freq, k_start, mc, stats, max_k=None):
    """Levels k >= k_start, shared by Apriori, PCY (after its pair pass) and SON's
    local miner. `freq` maps itemset tuple -> count and is extended in place."""
    k = k_start
    prev = [t for t in freq if len(t) == k - 1]
    while prev and (max_k is None or k <= max_k):
        cands = generate_candidates(prev, k)
        if not cands:
            break
        counts = count_candidates(baskets, cands, k)
        stats["passes"] += 1
        stats["candidates"][k] = len(cands)
        prev = [c for c, n in counts.items() if n >= mc]
        for c in prev:
            freq[c] = counts[c]
        k += 1
    return freq


def new_stats():
    return {"passes": 0, "candidates": {}}
