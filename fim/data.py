"""Turn the Instacart CSVs into baskets, and cache them so every benchmark run
loads the data in about a second instead of re-parsing 32 million CSV rows.

Representation
--------------
A basket is a sorted tuple of *dense integer item IDs* (0 .. n_items-1).
Sorted tuples matter: every algorithm then sees each pair (i, j) with i < j in
exactly one order, so pair keys are canonical and outputs can be compared.

On disk we store all baskets in CSR form (two NumPy arrays):
    items  = all item IDs, basket after basket
    indptr = where each basket starts, so basket b = items[indptr[b]:indptr[b+1]]
"""
import os
import pickle

import numpy as np
import pandas as pd


def _read(data_dir, name, cols):
    return pd.read_csv(os.path.join(data_dir, name), usecols=cols)


def item_column(data_dir, level):
    """Map raw product_id -> the item we mine: the product itself, or its aisle."""
    products = _read(data_dir, "products.csv", ["product_id", "aisle_id"])
    if level == "product":
        return None
    if level == "aisle":
        return products.set_index("product_id")["aisle_id"]
    raise ValueError(level)


def to_csr(order_ids, item_ids):
    """Group (order, item) rows into sorted, de-duplicated baskets (CSR arrays)."""
    df = pd.DataFrame({"o": order_ids, "i": item_ids}).drop_duplicates()
    df = df.sort_values(["o", "i"], kind="stable")
    o = df["o"].to_numpy()
    starts = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
    indptr = np.r_[starts, len(o)].astype(np.int64)
    return o[starts], indptr, df["i"].to_numpy().astype(np.int32)


def prepare(data_dir, out_dir, sample_frac=1.0, seed=0):
    """Read the CSVs once and write cache files used by all experiments.

    Writes, for level in {product, aisle}:
      baskets_<level>.npz : prior-order baskets in CSR form (what we mine)
      recsys_<level>.pkl  : per-user data for the next-basket recommender
    """
    os.makedirs(out_dir, exist_ok=True)
    orders = _read(data_dir, "orders.csv", ["order_id", "user_id", "eval_set", "order_number"])
    prior = _read(data_dir, "order_products__prior.csv", ["order_id", "product_id"])
    train = _read(data_dir, "order_products__train.csv", ["order_id", "product_id"])

    if sample_frac < 1.0:  # sample USERS (not orders) so each user's history stays intact
        users = orders["user_id"].drop_duplicates().sample(frac=sample_frac, random_state=seed)
        orders = orders[orders["user_id"].isin(users)]
        prior = prior[prior["order_id"].isin(orders["order_id"])]
        train = train[train["order_id"].isin(orders["order_id"])]

    for level in ("product", "aisle"):
        mapping = item_column(data_dir, level)
        raw_prior = prior["product_id"] if mapping is None else prior["product_id"].map(mapping)
        raw_train = train["product_id"] if mapping is None else train["product_id"].map(mapping)

        # dense re-encoding 0..n-1 (ordered by raw id so it is reproducible)
        vocab = np.unique(np.r_[raw_prior.to_numpy(), raw_train.to_numpy()])
        enc = pd.Series(np.arange(len(vocab), dtype=np.int32), index=vocab)

        oids, indptr, items = to_csr(prior["order_id"].to_numpy(), enc[raw_prior].to_numpy())
        np.savez_compressed(os.path.join(out_dir, f"baskets_{level}.npz"),
                            order_ids=oids, indptr=indptr, items=items, vocab=vocab)

        # ---- recommender split -------------------------------------------------
        # held-out basket = each user's 'train' order (their true LAST order);
        # antecedent A    = that user's last PRIOR order;
        # history         = everything the user bought in prior orders.
        basket_of = {int(o): items[indptr[b]:indptr[b + 1]] for b, o in enumerate(oids)}
        pr = orders[orders["eval_set"] == "prior"].sort_values(["user_id", "order_number"])
        heldout_orders = orders[orders["eval_set"] == "train"].set_index("user_id")["order_id"]
        t_oids, t_indptr, t_items = to_csr(train["order_id"].to_numpy(), enc[raw_train].to_numpy())
        truth_of = {int(o): t_items[t_indptr[b]:t_indptr[b + 1]] for b, o in enumerate(t_oids)}

        users = {}
        for uid, g in pr.groupby("user_id", sort=False):
            if uid not in heldout_orders.index:
                continue
            ho = int(heldout_orders[uid])
            if ho not in truth_of:
                continue
            seq = [basket_of[int(o)] for o in g["order_id"] if int(o) in basket_of]
            if not seq:
                continue
            hist_items, hist_counts = np.unique(np.concatenate(seq), return_counts=True)
            users[int(uid)] = {
                "A": tuple(int(x) for x in seq[-1]),
                "history": dict(zip(hist_items.tolist(), hist_counts.tolist())),
                "truth": set(truth_of[ho].tolist()),
            }
        with open(os.path.join(out_dir, f"recsys_{level}.pkl"), "wb") as f:
            pickle.dump(users, f)
        print(f"[{level}] {len(oids):,} prior baskets, {len(vocab):,} items, "
              f"{len(items):,} records, {len(users):,} users with a held-out order")


def load_baskets(cache_dir, level):
    """Load cached baskets as a list of sorted tuples of ints (what the algorithms take)."""
    z = np.load(os.path.join(cache_dir, f"baskets_{level}.npz"))
    indptr, items = z["indptr"], z["items"]
    n_items = int(items.max()) + 1 if len(items) else 0
    ints = list(range(n_items))  # reuse one Python int object per item -> far less RAM
    flat = list(map(ints.__getitem__, items.tolist()))
    return [tuple(flat[indptr[b]:indptr[b + 1]]) for b in range(len(indptr) - 1)]


def load_recsys(cache_dir, level):
    with open(os.path.join(cache_dir, f"recsys_{level}.pkl"), "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Parse Instacart CSVs into cached baskets.")
    ap.add_argument("--data", required=True, help="folder containing the Instacart CSVs")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--sample-frac", type=float, default=1.0,
                    help="fraction of USERS to keep (e.g. 0.1 for fast experiments)")
    a = ap.parse_args()
    prepare(a.data, a.out, a.sample_frac)
