"""Association rules + next-basket recommendation, with ONE repeat-purchase policy
applied identically to every method AND to the ground truth (reviewer correction).

Setup (Instacart's own split):
  mine rules on all 'prior' orders; for each user the held-out basket is their
  'train' order (their true last order), and the antecedent set A is their last
  prior order.

Methods
  rules    : rules X => {y} with X a subset of A, y not in X, lift > 1; score(y) = max confidence
  popular  : globally most-bought items
  userfreq : the user's own most-bought items (ties -> global popularity)

Repeat-purchase policies (same exclusion set E_u for all methods and the truth)
  all : E_u = {}                 -> any item may be recommended; truth = whole held-out basket
  new : E_u = user's history     -> only never-bought items; truth = new items only;
                                    userfreq has nothing to offer by construction -> reported as N/A
"""
import argparse
import os
from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd

from .data import load_baskets, load_recsys
from .fpgrowth import fpgrowth


def make_rules(freq, n_baskets, min_lift=1.0):
    """All single-consequent rules X => {y} from the frequent itemsets.
    conf = c(X u y)/c(X), lift = conf / (c(y)/N). Every subset of a frequent
    itemset is frequent, so c(X) and c(y) are always available."""
    index = defaultdict(list)
    n_rules = 0
    for z, cz in freq.items():
        if len(z) < 2:
            continue
        for y in z:
            x = tuple(i for i in z if i != y)
            conf = cz / freq[x]
            lift = conf / (freq[(y,)] / n_baskets)
            if lift > min_lift:
                index[x].append((y, conf))
                n_rules += 1
    return index, n_rules


def rule_scores(A, index, max_ante):
    usable = [i for i in A if (i,) in index or max_ante > 1]
    scores = {}
    for k in range(1, max_ante + 1):
        if k > 1 and len(usable) > 40:            # very large baskets: cap the subset enumeration
            usable = usable[:40]
        for x in combinations(usable, k):
            for y, conf in index.get(x, ()):
                if conf > scores.get(y, 0.0):
                    scores[y] = conf
    return scores


def top_n(scored_items, excluded, n):
    """scored_items: iterable of items already in ranked order."""
    out = []
    for i in scored_items:
        if i not in excluded:
            out.append(i)
            if len(out) == n:
                break
    return out


def evaluate(users, freq, n_baskets, global_rank, n=10, policies=("all", "new"), fill=False):
    index, n_rules = make_rules(freq, n_baskets)
    max_ante = max((len(x) for x in index), default=1)
    pop_pos = {i: r for r, i in enumerate(global_rank)}
    rows = []
    for policy in policies:
        agg = {m: Counter() for m in ("rules", "popular", "userfreq")}
        for u in users.values():
            excluded = set(u["history"]) if policy == "new" else set()
            truth = u["truth"] - excluded
            if not truth:
                continue                                   # nothing to predict for this user
            sc = rule_scores(u["A"], index, max_ante)
            ranked = {
                "rules": sorted(sc, key=lambda y: (-sc[y], pop_pos.get(y, 1e9))),
                "popular": global_rank,
                "userfreq": sorted(u["history"], key=lambda i: (-u["history"][i], pop_pos.get(i, 1e9))),
            }
            for m, r in ranked.items():
                recs = top_n(r, excluded, n)
                if fill and len(recs) < n:                 # same padding rule for every method
                    recs += top_n(global_rank, excluded | set(recs), n - len(recs))
                hits = len(set(recs) & truth)
                a = agg[m]
                a["users"] += 1
                a["hit"] += hits > 0
                a["recall"] += hits / len(truth)
                a["precision"] += hits / n
                a["list_len"] += len(recs)
        for m, a in agg.items():
            na = policy == "new" and m == "userfreq"
            k = max(1, a["users"])
            rows.append({"policy": policy, "fill": fill, "method": m, "users": a["users"],
                         f"hit@{n}": None if na else a["hit"] / k,
                         f"recall@{n}": None if na else a["recall"] / k,
                         f"precision@{n}": None if na else a["precision"] / k,
                         "avg_list_len": None if na else a["list_len"] / k,
                         "n_rules": n_rules})
    return rows


def main():
    ap = argparse.ArgumentParser(description="Rule-based next-basket recommendation vs baselines")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--level", default="product")
    ap.add_argument("--support", type=float, default=0.001)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="results/recommend.csv")
    a = ap.parse_args()

    baskets = load_baskets(a.cache, a.level)
    users = load_recsys(a.cache, a.level)
    freq, _ = fpgrowth(baskets, a.support)          # any algorithm gives the same itemsets
    counts = Counter(i for b in baskets for i in b)
    global_rank = [i for i, _ in counts.most_common()]
    rows = []
    for fill in (False, True):
        rows += evaluate(users, freq, len(baskets), global_rank, a.n, fill=fill)
    df = pd.DataFrame(rows)
    df.insert(0, "support", a.support)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
