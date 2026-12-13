# Mining the Grocery Cart at Scale

A Rutgers University CS550 Massive Data Mining team project comparing frequent itemset algorithms on Instacart baskets. The study asks when pair filtering, prefix trees, and partitioned mining pay off as support and basket granularity change. It also evaluates whether association rules improve next-basket recommendations over simple baselines.

[Original final report](docs/MassiveDataMiningProjectReport.pdf) · [Original presentation](docs/Mining%20the%20Grocery%20Cart%20at%20Scale.pptx)

## Data and methods

The archived experiment sampled 10% of users with seed 0, preserving each sampled user's order history. It mined **320,935 prior baskets** and **41,364 distinct products** in those baskets. The report records approximately **3.2 million order-product records** (3,227,833). Product baskets and their aisle-level equivalents are mined separately.

| Implementation | Approach |
|---|---|
| Apriori | Counts candidates level by level and prunes candidates whose subsets are infrequent. |
| PCY | Hashes pairs into buckets in pass 1 and filters pairs using frequent buckets before exact counting. |
| Python FP-Growth | Compresses baskets into weighted prefix trees and mines conditional trees. |
| Spark SON | Runs Apriori at the same fractional support in each partition, then recounts the union of local candidates globally. |
| Spark MLlib FP-Growth | Runs the JVM-backed implementation with a support threshold chosen to match the project's integer cutoff. |

**Tier A** compares the three single-core Python miners on preloaded baskets. Runtime is the median of three runs, and peak Python allocation in MiB is measured separately with `tracemalloc`. **Tier B** compares SON and MLlib on one machine running Spark in local mode with 12-way parallelism in the archived experiment. It uses a warm-up and median of three timed runs. It excludes initial RDD distribution and materialization, and includes the miner's count jobs and, for MLlib, DataFrame creation and materialization. The two-job Spark baseline is measured separately. These are within-tier comparisons. The study did not benchmark a multi-node cluster.

## Archived results

These findings come from the original experiment. Runtimes and rankings depend on the dataset, machine, and benchmark settings.

- **Correctness.** All five implementations returned identical frequent itemsets and support counts across all eight archived support and granularity settings, including the tested partition variants.
- **PCY.** At the default bucket count, PCY filtered **99.1–99.7%** of product-level candidate pairs. At 0.05% product support, textbook pass-2 memory fell from **23.2 MB to approximately 0.75 MB**. This is a modeled estimate, separate from measured peak Python allocations of **216.4 MiB for Apriori and 19.6 MiB for PCY** at that setting.
- **SON.** At 0.05% product support, false-positive candidates rose from **994 at two partitions to 41,671 at 32**. The one-partition run had **zero** false-positive candidates. Global recount removed these intermediate candidates. The separate two-job Spark baseline rose from **about 1.5 s to 43 s** between one and 32 partitions. Across the tested product supports at two partitions, MLlib took **1.8–5.1 times as long as SON**, measured end to end.
- **Granularity.** Apriori had the lowest single-core median runtime at every tested product support. At the lowest tested aisle support, 0.5%, Python FP-Growth took **9.89 s** versus **18.12 s** for Apriori.

[Single-core product benchmarks](results_0.1/tierA_product.csv) · [Spark product benchmarks](results_0.1/tierB_product.csv) · [PCY bucket sweep](results_0.1/pcy_buckets_product_s0.001.csv) · [Archived benchmark figure](results_0.1/report_figures/tierA.pdf)

## Association rules and next-basket evaluation

The analysis mined **4,621** single-consequent rules with lift greater than 1 at 0.1% product support. Rules are mined from prior baskets, applied to the user's latest prior basket, and ranked by maximum confidence for each proposed product. The held-out target is the user's Instacart `train` order. The evaluation reports recall, hit rate, and precision at 10. Precision uses 10 as the denominator even for shorter lists.

- **All items, 13,120 users.** The purchase-history baseline with popularity backfill achieved **32.74% recall@10** and **85.59% hit rate**.
- **New items, 10,657 users with nonempty eligible targets.** Previously purchased items are excluded from predictions and ground truth. Rules with popularity backfill achieved **4.21% recall@10**, versus **3.92%** for global popularity. Rules without backfill achieved **3.33%**. The small improvement was not tested for statistical significance.

[Archived recommendation results](results_0.1/recommend.csv) · [Archived recommendation figure](results_0.1/report_figures/recommend.pdf)

## Repository structure

- `fim/` contains basket preparation, miners, benchmarks, verifier, plotting, and recommendation code.
- `tests/` contains synthetic correctness tests and verification regressions.
- `scripts/` contains synthetic data and report figure and table builders.
- `data/` contains only a placeholder for the local Instacart CSVs.
- `results_0.1/` contains archived aggregate CSVs, figures, and LaTeX tables.
- `docs/` contains the original report and presentation.

## Setup

The original experiment ran on Windows with **Python 3.11, PySpark 4.0.1, and Java 17**. Use Java 17 for the documented Spark setup and check that `java -version` works in the same shell. The requirements also include NumPy, pandas, Matplotlib, and pytest. Use Bash for `run_all.sh` (for example, on macOS or Linux, or Git Bash on Windows).

```sh
python -m pip install -r requirements.txt
java -version
```

### Synthetic run

From the repository root, run:

```sh
bash run_all.sh synthetic
```

This creates fake data locally, runs the correctness tests and benchmark suites, checks that every expected itemset output exists and agrees, and creates quick-look plots. It does not call the archived-experiment report builders. The synthetic product-level sweep uses up to four Spark partitions to limit SON candidate growth on local machines. The default sample fraction is 0.1 in both modes. To use all synthetic users, run `bash run_all.sh synthetic 1.0`.

### Real-data run

The real-data workflow requires a local copy of [The Instacart Online Grocery Shopping Dataset 2017](https://tech.instacart.com/3-million-instacart-orders-open-sourced-d40d29ead6f2) obtained under the applicable dataset terms. The data is not included, and the original Kaggle and Instacart download pages returned HTTP 404 when checked. If you already have authorized access to the data, place these four required CSVs directly in `data/`:

- `orders.csv`
- `order_products__prior.csv`
- `order_products__train.csv`
- `products.csv`

The pipeline samples users before building product-level and aisle-level basket caches. Run `bash run_all.sh real 0.1` for the archived sample fraction and benchmark grid. Use `bash run_all.sh real 1.0` to use all users. The full run is substantially larger. The archived product Spark sweep alone took about three hours on the original laptop. The runner creates a fresh directory under `runs/` on each invocation and prints it on success. The cache and output files remain in that directory. Individual commands accept `--out` where applicable. Keep those outputs separate from `results_0.1/`.

If the active Python is not the intended interpreter, use `PY="py -3.11" bash run_all.sh synthetic` with the Windows Python launcher, or activate the desired environment before running Bash. The original team reported Spark worker crashes with Python 3.13 on Windows.

### Tests and exact output verification

```sh
# No dataset or Java required
python -m pytest -q tests/test_verify.py tests/test_correctness.py -k 'not spark'

# Includes the synthetic Spark correctness test and requires Java
python -m pytest -q tests
```

For a standalone benchmark grid, pass the same supports and partitions to the verifier. For example, a product run with support 0.01 and partitions 1 and 2 uses:

```sh
python -m fim.verify --results runs/example --grid product 0.01 1,2
```

Repeat `--grid` for each granularity. If the benchmark used custom algorithm lists, pass matching `--python-algos` and `--spark-algos` lists. Use only trusted itemset pickle files generated locally. The public copy omits the archived pickles, so repeating exact verification of the original grid requires regenerating those outputs with the original data and configuration.

### Rebuild figures and tables offline

The saved aggregate CSVs suffice to rebuild the charts and tables. No Instacart data or Spark session is needed. Use a scratch output directory to preserve the archive.

```sh
mkdir -p scratch/offline
cp results_0.1/*.csv scratch/offline/
python -m fim.plots --results scratch/offline
python scripts/report_figures.py results_0.1 scratch/offline/report_figures
python scripts/report_tables.py results_0.1 scratch/offline/report_tables
```

## Limitations

The experiments used a 10% user sample on one laptop. Spark timings include framework and language overhead and do not establish multi-node scaling. The memory model and measured Python allocations answer different questions. The recommendation code caps multi-item antecedent enumeration for large baskets. Results describe this setup, and the new-item gain has no uncertainty estimate.

## Team attribution

**Sridevi Mudiyanur Ramamurthy** and **Zeba Afreen** completed this academic project at Rutgers University. Both authors contributed to project design, literature review, interpretation, conclusions, and presentation preparation. The original report records each author's contributions.

### My Contributions — Zeba Afreen

I contributed to the research methodology and comparative performance analysis, including PCY hash-bucket analysis and SON partition scalability. I worked on association-rule mining and next-basket recommendation evaluation, prepared experimental visualizations and performance comparisons, interpreted results, and contributed to writing and formatting the report and preparing and delivering the presentation.
