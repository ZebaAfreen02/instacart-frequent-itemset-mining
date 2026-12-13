"""Generate a small FAKE dataset with exactly the same files and columns as the
real Instacart dataset, so the whole pipeline can be tested without Kaggle.

It plants structure that the algorithms should find:
  * product popularity follows a Zipf (long-tail) distribution, like real groceries
  * a few "bundles" (e.g. pasta + sauce + parmesan) are bought together often
  * each user has personal favourites they reorder, like real Instacart users

Usage:  python scripts/make_synthetic.py --out data/synthetic --users 3000
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--products", type=int, default=2000)
    ap.add_argument("--aisles", type=int, default=134)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    # ---- catalogue: products.csv, aisles.csv, departments.csv
    pids = np.arange(1, a.products + 1)
    aisle_of = rng.integers(1, a.aisles + 1, size=a.products)
    pd.DataFrame({"product_id": pids, "product_name": [f"product_{p}" for p in pids],
                  "aisle_id": aisle_of, "department_id": (aisle_of % 21) + 1}
                 ).to_csv(f"{a.out}/products.csv", index=False)
    pd.DataFrame({"aisle_id": np.arange(1, a.aisles + 1),
                  "aisle": [f"aisle_{i}" for i in range(1, a.aisles + 1)]}
                 ).to_csv(f"{a.out}/aisles.csv", index=False)
    pd.DataFrame({"department_id": np.arange(1, 22),
                  "department": [f"dept_{i}" for i in range(1, 22)]}
                 ).to_csv(f"{a.out}/departments.csv", index=False)

    # ---- purchasing behaviour
    pop = 1.0 / np.arange(1, a.products + 1) ** 1.1          # Zipf popularity
    pop /= pop.sum()
    bundles = [rng.choice(a.products, size=rng.integers(2, 5), replace=False, p=pop)
               for _ in range(40)]                           # planted co-purchases

    orders, prior_rows, train_rows = [], [], []
    oid = 1
    for u in range(1, a.users + 1):
        favs = rng.choice(a.products, size=8, replace=False, p=pop)
        n_orders = rng.integers(4, 15)
        for k in range(1, n_orders + 1):
            size = max(1, int(rng.poisson(9)))
            items = set(rng.choice(favs, size=min(len(favs), rng.integers(0, 5)), replace=False))
            if rng.random() < 0.5:                           # sometimes add a bundle
                items.update(bundles[rng.integers(len(bundles))])
            while len(items) < size:
                items.add(int(rng.choice(a.products, p=pop)))
            last = k == n_orders
            eval_set = ("train" if rng.random() < 0.8 else "test") if last else "prior"
            orders.append((oid, u, eval_set, k, int(rng.integers(0, 7)), int(rng.integers(0, 24)),
                           np.nan if k == 1 else float(rng.integers(1, 31))))
            if eval_set != "test":                           # test orders have no products (as in the real data)
                rows = prior_rows if eval_set == "prior" else train_rows
                for pos, it in enumerate(items, 1):
                    rows.append((oid, int(pids[it]), pos, int(it in favs)))
            oid += 1

    pd.DataFrame(orders, columns=["order_id", "user_id", "eval_set", "order_number", "order_dow",
                                  "order_hour_of_day", "days_since_prior_order"]
                 ).to_csv(f"{a.out}/orders.csv", index=False)
    cols = ["order_id", "product_id", "add_to_cart_order", "reordered"]
    pd.DataFrame(prior_rows, columns=cols).to_csv(f"{a.out}/order_products__prior.csv", index=False)
    pd.DataFrame(train_rows, columns=cols).to_csv(f"{a.out}/order_products__train.csv", index=False)
    print(f"wrote {len(orders)} orders, {len(prior_rows)} prior rows to {a.out}")


if __name__ == "__main__":
    main()
