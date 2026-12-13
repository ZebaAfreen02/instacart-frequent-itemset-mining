"""Regenerate the report figures (PDF) from the result CSVs.
Usage: python scripts/report_figures.py results_0.1 report_figures
"""
import os
import json, sys
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
C = {"apriori": "#257de0", "pcy": "#f47230", "fpgrowth": "#00b894", "son": "#257de0", "mllib": "#f47230"}
NAME = {"apriori": "Apriori", "pcy": "PCY", "fpgrowth": "FP-Growth", "son": "SON", "mllib": "MLlib FP-Growth"}
TXT, SEC, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": SEC, "axes.labelcolor": TXT,
    "xtick.color": SEC, "ytick.color": SEC, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
MK = {"apriori": "o", "pcy": "s", "fpgrowth": "^", "son": "o", "mllib": "s"}

a_p = pd.read_csv(f"{R}/tierA_product.csv"); a_a = pd.read_csv(f"{R}/tierA_aisle.csv")
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
for i, (df, col, title) in enumerate([(a_p, "time_median_s", "Runtime, product level"),
                                      (a_a, "time_median_s", "Runtime, aisle level"),
                                      (a_p, "peak_mem_mb", "Peak memory, product level")]):
    for algo, g in df.groupby("algo", sort=False):
        g = g.sort_values("support")
        if col == "time_median_s":
            ts = g["times_s"].map(json.loads)
            lo = g[col] - ts.map(min); hi = ts.map(max) - g[col]
            ax[i].errorbar(g["support"] * 100, g[col], yerr=[lo, hi], marker=MK[algo], ms=4.5, lw=1.5,
                           color=C[algo], label=NAME[algo], capsize=2.5, elinewidth=1)
        else:
            ax[i].plot(g["support"] * 100, g[col], marker=MK[algo], ms=4.5, lw=1.5, color=C[algo], label=NAME[algo])
    ax[i].set_xscale("log"); ax[i].set_yscale("log"); ax[i].invert_xaxis()
    ax[i].set_xlabel("minimum support (%)"); ax[i].set_title(title, fontsize=9, color=TXT)
    ax[i].set_ylabel("seconds (median of 3)" if col == "time_median_s" else "MiB (tracemalloc)")
    xs = sorted(df["support"].unique() * 100)
    ax[i].set_xticks(xs); ax[i].set_xticklabels([f"{x:g}" for x in xs]); ax[i].minorticks_off()
    yt = [[0.5, 1, 2, 5, 10, 20, 50], [2, 5, 10, 20, 50], [1, 10, 100, 1000]][i]
    ax[i].set_yticks(yt); ax[i].set_yticklabels([f"{y:g}" for y in yt])
ax[0].legend(loc="upper left", fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{OUT}/tierA.pdf"); plt.close(fig)

pc = pd.read_csv(f"{R}/pcy_buckets_product_s0.001.csv")
fig, ax = plt.subplots(figsize=(3.3, 2.2))
lab = [f"{n:,}" for n in pc["n_buckets"]]
ax.bar(range(len(pc)), pc["pairs_eliminated_frac"] * 100, color=C["pcy"], width=0.6)
ax.axhline(200 / 3, color=SEC, ls="--", lw=1)
ax.text(-0.35, 70, "2/3 threshold", fontsize=7, color=SEC)
for i, v in enumerate(pc["pairs_eliminated_frac"] * 100):
    ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=7, color=TXT)
ax.set_xticks(range(len(pc))); ax.set_xticklabels(lab, rotation=20, fontsize=7)
ax.set_ylim(0, 112); ax.set_ylabel("pairs eliminated (%)"); ax.set_xlabel("number of buckets")
fig.tight_layout(); fig.savefig(f"{OUT}/pcy_buckets.pdf"); plt.close(fig)

b = pd.read_csv(f"{R}/tierB_product.csv"); s0 = 0.0005
son = b[(b.algo == "son") & (b.support == s0)].sort_values("partitions")
ml = b[(b.algo == "mllib") & (b.support == s0)].sort_values("partitions")
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
ax[0].bar(range(len(son)), son["son_false_positives"], color=C["son"], width=0.6)
for i, v in enumerate(son["son_false_positives"]):
    ax[0].text(i, v * 1.05 + 50, f"{int(v):,}", ha="center", fontsize=7, color=TXT)
ax[0].set_xticks(range(len(son))); ax[0].set_xticklabels([str(p) for p in son["partitions"]])
ax[0].set_xlabel("partitions p"); ax[0].set_ylabel("false-positive candidates"); ax[0].set_ylim(0, 47000)
ax[0].set_title("SON false positives (true itemsets: 10,836)", fontsize=9, color=TXT)
x = range(len(son))
ax[1].bar(x, son["time_median_s"], color=C["son"], width=0.6, label="SON (end-to-end)")
ax[1].bar(x, son["spark_overhead_s"], color="#9aa3b2", width=0.3, label="Two-job Spark baseline")
idx = [list(son["partitions"]).index(p) for p in ml["partitions"]]
ax[1].plot(idx, ml["time_median_s"], marker="s", ms=4.5, lw=1.5, color=C["mllib"], label="MLlib FP-Growth (end-to-end)")
ax[1].set_xticks(list(x)); ax[1].set_xticklabels([str(p) for p in son["partitions"]])
ax[1].set_xlabel("partitions p"); ax[1].set_ylabel("seconds (median of 3)")
ax[1].set_title("Runtime, product level, s = 0.05%", fontsize=9, color=TXT); ax[1].legend(fontsize=6.5, loc="upper left"); ax[1].set_ylim(0, 175)
fig.tight_layout(); fig.savefig(f"{OUT}/son.pdf"); plt.close(fig)

r = pd.read_csv(f"{R}/recommend.csv"); r = r[r["fill"] == True]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.0), sharex=True)
order = ["userfreq", "popular", "rules"]; nm = {"userfreq": "Own history", "popular": "Popular", "rules": "Rules"}
col = {"userfreq": "#00b894", "popular": "#257de0", "rules": "#f47230"}
for k, pol in enumerate(["all", "new"]):
    g = r[r.policy == pol].set_index("method")
    for i, m in enumerate(order):
        v = g.loc[m, "recall@10"]
        if pd.isna(v):
            ax[k].text(0.012, i, "N/A by construction", va="center", fontsize=7.5, color=SEC)
        else:
            ax[k].barh(i, v, color=col[m], height=0.55); ax[k].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=7.5, color=TXT)
    ax[k].set_yticks(range(3)); ax[k].set_yticklabels([nm[m] for m in order]); ax[k].invert_yaxis()
    ax[k].set_xlabel("recall@10"); ax[k].grid(axis="y", visible=False)
    ax[k].set_title(("All items" if pol == "all" else "New items only") + f" ({int(g['users'].iloc[0]):,} users)", fontsize=9, color=TXT)
ax[0].set_xlim(0, 0.38)
fig.tight_layout(); fig.savefig(f"{OUT}/recommend.pdf"); plt.close(fig)
print("ok")
