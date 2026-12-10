#!/usr/bin/env bash
# All experiments, then all figures and numbers. Takes many hours; see README.
# Each step continues from the cache, so this can be restarted after an interruption.
set -euo pipefail
cd "$(dirname "$0")"

python -m experiments.run_main
python -m experiments.run_rd
python -m experiments.run_lfzip_table
python -m experiments.run_sz3 || echo "SZ3 comparison skipped or failed, see above"
python -m experiments.run_zfp || echo "ZFP comparison skipped or failed, see above"
python -m experiments.run_concat_vs_reset
# Last, with nothing else running: parallel load distorts the timings
python -m experiments.run_resources || echo "resource benchmark skipped or failed, see above"

python make_figures.py
python paper_numbers.py | tee results/paper_numbers.txt
