"""Verify complete benchmark grids using trusted, locally generated itemsets."""

import argparse
import pickle
from math import isfinite
from pathlib import Path


def expected_outputs(grids, python_algos, spark_algos):
    groups = {}
    for level, support_list, partition_list in grids:
        supports = [float(s) for s in support_list.split(",")]
        partitions = [int(p) for p in partition_list.split(",")]
        if (level not in {"product", "aisle"} or
                any(not isfinite(s) or not 0 < s <= 1 for s in supports) or
                any(p < 1 for p in partitions)):
            raise ValueError("Use product/aisle, supports in (0, 1], and positive partitions")
        names = set(python_algos)
        # Match bench_spark: MLlib at p=1 is skipped in a partition sweep.
        names.update(f"{algo}_p{p}" for algo in spark_algos for p in partitions
                     if not (algo == "mllib" and p == 1 and len(partitions) > 1))
        if len(names) < 2:
            raise ValueError("At least two distinct outputs are needed for comparison")
        for s in supports:
            if (level, s) in groups:
                raise ValueError(f"Repeated setting: {level} s={s}")
            groups[level, s] = {f"{level}_s{s}_{name}.pkl" for name in names}
    return groups


def verify(results, groups):
    itemsets = Path(results) / "itemsets"
    found = {p.name for p in itemsets.glob("*.pkl") if p.is_file()}
    if not found or not groups:
        print("No itemset outputs or no expected settings")
        return 1

    expected = set().union(*groups.values())
    missing, extra = expected - found, found - expected
    if missing or extra:
        for label, names in (("Missing", missing), ("Unexpected", extra)):
            for name in sorted(names):
                print(f"{label}: {name}")
        return 1

    ok = True
    for (level, support), filenames in sorted(groups.items()):
        reference = None
        bad = []
        for name in sorted(filenames):
            with (itemsets / name).open("rb") as f:
                counts = pickle.load(f)
            if not isinstance(counts, dict):
                print(f"Invalid itemset dictionary: {name}")
                return 1
            if reference is None:
                reference = counts
            elif counts != reference:
                bad.append(name)
        ok &= not bad
        status = "DIFF" if bad else "OK"
        print(f"{status} {level} s={support}: {len(reference)} itemsets, "
              f"{len(filenames)} outputs" + (f"; mismatch: {', '.join(bad)}" if bad else ""))
    print("ALL IDENTICAL" if ok else "MISMATCHES FOUND")
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--grid", nargs=3, metavar=("LEVEL", "SUPPORTS", "PARTITIONS"),
                        action="append", required=True, help="Repeat for each benchmark grid")
    parser.add_argument("--python-algos", default="apriori,pcy,fpgrowth")
    parser.add_argument("--spark-algos", default="son,mllib")
    args = parser.parse_args()
    python_algos = args.python_algos.split(",") if args.python_algos else []
    spark_algos = args.spark_algos.split(",") if args.spark_algos else []
    if set(python_algos) - {"apriori", "pcy", "fpgrowth"} or set(spark_algos) - {"son", "mllib"}:
        parser.error("Unknown algorithm")
    try:
        groups = expected_outputs(args.grid, python_algos, spark_algos)
    except ValueError as error:
        parser.error(str(error))
    return verify(args.results, groups)


if __name__ == "__main__":
    raise SystemExit(main())
