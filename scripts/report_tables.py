"""Regenerate the report appendix tables (LaTeX) from the result CSVs.
Usage: python scripts/report_tables.py results_0.1 report_tables
"""
import os
import json, sys
import pandas as pd
R, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
NAME = {"apriori": "Apriori", "pcy": "PCY", "fpgrowth": "FP-Growth", "son": "SON", "mllib": "MLlib"}
def pct(x): return f"{x*100:g}\\%"
L = []
L.append(r"\begin{table}[h]\centering\small")
L.append(r"\caption{Tier A, all settings. Runtime: median of three runs (min--max). Memory: peak Python allocation in MiB. Passes count every pass over the data, including a final candidate pass that may find no new itemsets.}\label{tab:tierA_full}")
L.append(r"\begin{tabular}{llrlrrrr}\toprule")
L.append(r"Level & $s$ & Itemsets & Algorithm & Time (s) & Range (s) & Memory (MiB) & Passes \\ \midrule")
for lvl in ["product", "aisle"]:
    d = pd.read_csv(f"{R}/tierA_{lvl}.csv")
    for s_ in sorted(d.support.unique(), reverse=True):
        g = d[d.support == s_]
        for i, (_, r) in enumerate(g.iterrows()):
            t = json.loads(r.times_s)
            first = i == 0
            L.append(f"{lvl.capitalize() if first else ''} & {pct(s_) if first else ''} & {f'{r.n_frequent:,}' if first else ''} & {NAME[r.algo]} & {r.time_median_s:.2f} & {min(t):.2f}--{max(t):.2f} & {r.peak_mem_mb:.1f} & {r.passes} \\\\")
        L.append(r"\addlinespace[2pt]")
    L.append(r"\midrule" if lvl == "product" else "")
L.append(r"\bottomrule\end{tabular}\end{table}")
for lvl, label in [("product", "tab:tierB_product"), ("aisle", "tab:tierB_aisle")]:
    d = pd.read_csv(f"{R}/tierB_{lvl}.csv")
    sup = sorted(d.support.unique(), reverse=True)
    L.append(r"\begin{table}[h]\centering\small\setlength{\tabcolsep}{3.5pt}")
    L.append(f"\\caption{{Tier B, {lvl} level. Median runtime in seconds; FP = SON false-positive candidates; overhead = measured Spark job overhead for $p$ partitions.}}\\label{{{label}}}")
    L.append(r"\begin{tabular}{rr" + "rrr" * len(sup) + r"}\toprule")
    L.append(r" & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$s = {pct(x)}$}}" for x in sup) + r" \\")
    L.append(r"$p$ & Overhead & " + " & ".join(["SON & FP & MLlib"] * len(sup)) + r" \\ \midrule")
    for p_ in sorted(d.partitions.unique()):
        g = d[d.partitions == p_]
        cells = []
        for x in sup:
            so = g[(g.algo == "son") & (g.support == x)]; ml = g[(g.algo == "mllib") & (g.support == x)]
            cells.append(f"{so.time_median_s.iloc[0]:.1f}" if len(so) else "--")
            cells.append(f"{int(so.son_false_positives.iloc[0]):,}" if len(so) else "--")
            cells.append(f"{ml.time_median_s.iloc[0]:.1f}" if len(ml) else "--")
        L.append(f"{p_} & {g.spark_overhead_s.iloc[0]:.1f} & " + " & ".join(cells) + r" \\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
rc = pd.read_csv(f"{R}/recommend.csv")
L.append(r"\begin{table}[h]\centering\small\setlength{\tabcolsep}{4pt}")
L.append(r"\caption{Next-basket recommendation, all settings (rules mined at $s = 0.1\%$, 4{,}621 rules). Metrics are averages over users; precision@10 divides by 10 even for lists shorter than 10. Backfill pads each list to 10 with popular items under the same exclusions. N/A: the own-history baseline cannot recommend new items.}\label{tab:rec_full}")
L.append(r"\begin{tabular}{llrlrrrr}\toprule")
L.append(r"Policy & Backfill & Users & Method & Hit@10 & Recall@10 & Precision@10 & Avg.\ list length \\ \midrule")
MN = {"rules": "Rules", "popular": "Popular", "userfreq": "Own history"}
first_block = True
for pol in ["all", "new"]:
    for fill in [False, True]:
        g = rc[(rc.policy == pol) & (rc.fill == fill)]
        for i, (_, row) in enumerate(g.iterrows()):
            f = lambda v, pct=True: "N/A" if pd.isna(v) else (f"{v*100:.2f}\\%" if pct else f"{v:.2f}")
            L.append(f"{(('All items' if pol == 'all' else 'New items') if i == 0 else '')} & {(('Yes' if fill else 'No') if i == 0 else '')} & {(f'{int(row.users):,}' if i == 0 else '')} & {MN[row.method]} & {f(row['hit@10'])} & {f(row['recall@10'])} & {f(row['precision@10'])} & {f(row['avg_list_len'], False)} \\\\")
        L.append(r"\addlinespace[2pt]")
L.append(r"\bottomrule\end{tabular}\end{table}")
open(f"{OUT}/tables.tex", "w").write("\n".join(L) + "\n")
print("ok")
