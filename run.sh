#!/bin/bash
# Task 1.5 pipeline.  Usage:
#   DATA_DIR=/path/to/zenodo_24968106 ./run.sh          # full: main.py -> reregister_channels.py -> extra_checks.py -> leakfree_cv.py -> make_figures.py
#   ./run.sh figures                                     # only redraw figures from shipped predictions/ + results/
#                                                        # (source_* figures are skipped if DATA_DIR is absent)
set -e
cd "$(dirname "$0")"
export DATA_DIR="${DATA_DIR:-./data/zenodo_24968106}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY="${PYTHON:-python}"
if [ "$1" != "figures" ]; then
  $PY -I src/main.py "$@"
  # side-check: re-fit the PL registration with each channel alone -> results/results.json
  $PY -I src/reregister_channels.py
fi
# retry: matplotlib occasionally segfaults in our environment
# cheap robustness checks (linear models, ~2 s) -> results/extra_checks.json
if [ "$1" != "figures" ]; then
  $PY -I src/extra_checks.py > /dev/null
  # HEADLINE protocol: per-fold registration + nested model selection (~80 s on GPU) -> results/leakfree_cv.json
  $PY -I src/leakfree_cv.py
fi
for i in 1 2 3; do $PY -I src/make_figures.py && break; done
