"""FP-Growth (Han, Pei & Yin 2000), single process, pure Python.

This is OUR implementation, written in the same style as Apriori and PCY, so the
Tier-A comparison is algorithm vs algorithm, not Python vs Spark's compiled JVM code.

Pass 1: count items.  Pass 2: insert each basket (frequent items only, sorted
by decreasing frequency) into a prefix tree, so shared prefixes share nodes.
Mining: for each item, collect the paths that end in it (its "conditional
pattern base"), build a smaller tree from them, and recurse. No candidates.
"""
from collections import Counter, defaultdict

from .common import min_count, new_stats


class _Node:
    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item, parent):
        self.item, self.count, self.parent, self.children = item, 0, parent, {}


def _build_tree(weighted_paths, mc):
    """weighted_paths: iterable of (tuple_of_items, weight).
    Returns (header: item -> list of nodes, item_counts) restricted to frequent items."""
    counts = Counter()
    for path, w in weighted_paths:
        for i in path:
            counts[i] += w
    freq = {i: c for i, c in counts.items() if c >= mc}
    if not freq:
        return {}, freq
    rank = {i: r for r, i in enumerate(sorted(freq, key=lambda i: (-freq[i], i)))}
    root = _Node(None, None)
    header = defaultdict(list)
    for path, w in weighted_paths:
        node = root
        for i in sorted((i for i in path if i in rank), key=rank.__getitem__):
            child = node.children.get(i)
            if child is None:
                child = node.children[i] = _Node(i, node)
                header[i].append(child)
            child.count += w
            node = child
    return header, freq


def _mine(header, freq, suffix, mc, out, stats):
    for item in sorted(freq, key=lambda i: (freq[i], i)):          # least frequent first
        new = tuple(sorted(suffix + (item,)))
        out[new] = freq[item]
        base = []                                                   # conditional pattern base
        for node in header[item]:
            path, p = [], node.parent
            while p.item is not None:
                path.append(p.item)
                p = p.parent
            if path:
                base.append((tuple(path), node.count))
        if base:
            stats["trees"] += 1
            h, f = _build_tree(base, mc)
            if f:
                _mine(h, f, suffix + (item,), mc, out, stats)


def fpgrowth(baskets, s, max_k=None):
    mc = min_count(s, len(baskets))
    stats = new_stats()
    stats["trees"] = 1
    # identical baskets are merged first (weight = multiplicity); this is standard
    weighted = list(Counter(baskets).items())
    header, freq = _build_tree(weighted, mc)
    stats["passes"] = 2
    stats["tree_nodes"] = sum(len(v) for v in header.values())
    out = {}
    _mine(header, freq, (), mc, out, stats)
    if max_k is not None:
        out = {k: v for k, v in out.items() if len(k) <= max_k}
    return out, stats
