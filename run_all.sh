#!/usr/bin/env bash
# Full pipeline. Usage (from this folder):
#   bash run_all.sh synthetic          # fake data in Instacart format, checks your setup works
#   bash run_all.sh real 0.1           # the 10% user sample reported in the paper (default)
#   bash run_all.sh real 1.0           # all users (much slower)
# Set PY to choose the interpreter, e.g.  PY="py -3.11" bash run_all.sh real 0.1
set -euo pipefail
MODE=${1:-real}
FRAC=${2:-0.1}
PY=${PY:-python}

case "$MODE" in
  synthetic|real) ;;
  *) echo "Usage: bash run_all.sh {synthetic|real} [sample_fraction]" >&2; exit 2 ;;
esac
mkdir -p runs
OUT=$(mktemp -d "runs/${MODE}.XXXXXX")
CACHE="$OUT/cache"

if [ "$MODE" = "synthetic" ]; then
  DATA="$OUT/data_synthetic"
  $PY scripts/make_synthetic.py --out "$DATA"
  SUP_P=0.01,0.005,0.002;  SUP_A=0.05,0.02,0.01
  PARTS_P=1,2,4;    PARTS_A=1,2,4,8;  REC_S=0.002
else
  DATA=data                                                   # the four required Instacart CSVs go in data/
  SUP_P=0.01,0.005,0.001,0.0005;  SUP_A=0.05,0.02,0.01,0.005
  PARTS_P=1,2,4,8,16,32;  PARTS_A=1,2,4,8;  REC_S=0.001         # partition grid used in the report
fi

$PY tests/test_correctness.py                                                     # 1. correctness tests
$PY -m fim.data --data $DATA --out $CACHE --sample-frac $FRAC                     # 2. parse CSVs (seed 0)
$PY -m fim.bench_python --cache $CACHE --level product --supports $SUP_P --out $OUT   # 3. Tier A
$PY -m fim.bench_python --cache $CACHE --level aisle   --supports $SUP_A --out $OUT
$PY -m fim.bench_spark  --cache $CACHE --level product --supports $SUP_P --partitions $PARTS_P --out $OUT  # 4. Tier B
$PY -m fim.bench_spark  --cache $CACHE --level aisle   --supports $SUP_A --partitions $PARTS_A --out $OUT
$PY -m fim.verify --results "$OUT" --grid product "$SUP_P" "$PARTS_P" \
    --grid aisle "$SUP_A" "$PARTS_A"                                                # 5. complete and identical?
$PY -m fim.pcy_analysis --cache $CACHE --level product --support $REC_S --out $OUT    # 6. PCY bucket sweep
$PY -m fim.recommend --cache $CACHE --support $REC_S --out $OUT/recommend.csv         # 7. recommender
$PY -m fim.plots --results $OUT                                                   # 8. quick-look figures
if [ "$MODE" = "synthetic" ]; then
  echo "Done. Results in $OUT/"
  exit 0
fi
$PY scripts/report_figures.py $OUT $OUT/report_figures                           # 9. report figures (PDF)
$PY scripts/report_tables.py  $OUT $OUT/report_tables                            # 10. report appendix tables
echo "Done. Results in $OUT/"
