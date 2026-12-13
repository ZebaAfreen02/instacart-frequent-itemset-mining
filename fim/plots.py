"""Make report figures from the CSVs in results/.

Usage:  python -m fim.plots --results results
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def tier_a(results, figs):
    for path in glob.glob(os.path.join(results, "tierA_*.csv")):
        df = pd.read_csv(path)
        level = df["level"].iloc[0]
        fig, axes = plt.subplots(1, 3, figsize=(10, 3))
        for algo, g in df.groupby("algo"):
            g = g.sort_values("support")
            axes[0].plot(g["support"] * 100, g["time_median_s"], "o-", label=algo)
            axes[1].plot(g["support"] * 100, g["peak_mem_mb"], "o-", label=algo)
            if algo != "fpgrowth":
                c2 = g["candidates_by_k"].map(lambda s: json.loads(s).get("2", 0))
                axes[2].plot(g["support"] * 100, c2, "o-", label=algo)
        for ax, t in zip(axes, ["runtime (s), median", "peak Python memory (MB)", "candidate pairs"]):
            ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
            ax.set_xlabel("min support (%)"); ax.set_title(t)
        axes[0].legend(frameon=False)
        fig.suptitle(f"Tier A (pure Python, 1 core) - {level} level")
        fig.tight_layout()
        fig.savefig(os.path.join(figs, f"tierA_{level}.png"))
        plt.close(fig)


def tier_b(results, figs):
    for path in glob.glob(os.path.join(results, "tierB_*.csv")):
        df = pd.read_csv(path)
        level = df["level"].iloc[0]
        son = df[df["algo"] == "son"]
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for s, g in son.groupby("support"):
            g = g.sort_values("partitions")
            axes[0].plot(g["partitions"], g["son_false_positives"], "o-", label=f"s={s:g}")
            axes[1].plot(g["partitions"], g["time_median_s"], "o-", label=f"SON s={s:g}")
        for s, g in df[df["algo"] == "mllib"].groupby("support"):
            g = g.sort_values("partitions")
            axes[1].plot(g["partitions"], g["time_median_s"], "s--", label=f"MLlib s={s:g}")
        ov = df.groupby("partitions")["spark_overhead_s"].first()
        axes[1].plot(ov.index, ov.values, "k:", label="Spark overhead")
        axes[0].set_title("SON false-positive candidates"); axes[1].set_title("runtime (s), median")
        for ax in axes:
            ax.set_xscale("log", base=2); ax.set_xlabel("partitions p")
        axes[0].legend(frameon=False); axes[1].legend(frameon=False, fontsize=7)
        fig.suptitle(f"Tier B (Spark local, {df['cores'].iloc[0]} cores) - {level} level")
        fig.tight_layout()
        fig.savefig(os.path.join(figs, f"tierB_{level}.png"))
        plt.close(fig)


def pcy_plot(results, figs):
    for path in glob.glob(os.path.join(results, "pcy_buckets_*.csv")):
        df = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(df["n_buckets"], df["pairs_eliminated_frac"], "o-")
        ax.axhline(2 / 3, color="gray", ls=":", label="2/3: PCY beats triangular array")
        ax.set_xscale("log"); ax.set_ylim(0, 1)
        ax.set_xlabel("number of buckets"); ax.set_ylabel("fraction of candidate pairs eliminated")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(figs, os.path.basename(path).replace(".csv", ".png")))
        plt.close(fig)


def rec_plot(results, figs):
    path = os.path.join(results, "recommend.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    df = df[df["fill"]]          # padded lists (popularity backfill), as in the report and slides
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, pol in zip(axes, ["all", "new"]):
        g = df[df["policy"] == pol]
        ax.bar(g["method"], g["recall@10"].fillna(0))
        for i, v in enumerate(g["recall@10"]):
            ax.text(i, 0 if pd.isna(v) else v, "N/A" if pd.isna(v) else f"{v:.3f}", ha="center", va="bottom")
        ax.set_title(f"recall@10 with backfill, policy = {pol}")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "recommend.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    figs = os.path.join(a.results, "figures")
    os.makedirs(figs, exist_ok=True)
    tier_a(a.results, figs); tier_b(a.results, figs); pcy_plot(a.results, figs); rec_plot(a.results, figs)
    print("figures in", figs, ":", sorted(os.listdir(figs)))


if __name__ == "__main__":
    main()
