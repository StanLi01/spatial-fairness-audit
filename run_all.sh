#!/usr/bin/env bash
# One-command reproduction of the full pipeline.
#
# Usage: ./run_all.sh [--fast]
#   --fast  skips the two injection runs (legacy notebook 05 and script 11, ~45 min);
#           script 15 then summarizes existing injection outputs if present.
#
# Prerequisite: place the three raw data files in data/raw/ per data/README.md,
# and `pip install -r requirements.txt` (a virtualenv is recommended).
#
# Expected runtime: notebooks 01-04 run in a few minutes each. Notebook 05
# (bias-injection harness) is the slow step -- it runs Local Moran's I many
# times in a single continuous process to amortize a one-time ~25s JIT
# compilation cost, and at its checked-in configuration (50 Monte Carlo
# replicates/effect-size level, 200 replicates total -- the resolved scale
# reported in the paper's Table 6 / Figure 5) takes roughly 15 minutes on a
# single CPU core. This is a substantial increase from an earlier 6-rep/level
# pilot; see the paper's Section 4.3 for why the larger run was necessary.
#
# Note on paths: `jupyter nbconvert --execute` runs each notebook with its
# OWN directory (notebooks/) as the working directory, not the directory
# this script is invoked from. All notebooks therefore reference data via
# "../data/..." and "../outputs"; the scripts/ (run directly with `python`,
# not through a notebook) use repo-root-relative paths instead, since they
# inherit this script's own working directory.

set -euo pipefail

FAST=0
[[ "${1:-}" == "--fast" ]] && FAST=1

mkdir -p data/processed outputs

echo "=== [1/8] Data load, clean, join, spatial-block split, baseline models, mitigation ==="
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 \
  notebooks/01_data_baseline_mitigation.ipynb

echo "=== [2/8] Local Moran's I / LISA residual analysis (C1) ==="
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 \
  notebooks/02_lisa_spatial_analysis.ipynb

echo "=== [3/8] SHAP attribution analysis (C1) ==="
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 \
  notebooks/03_shap_analysis.ipynb

echo "=== [4/8] SHAP-disparity audit module, feature ranking, fairness maps (C2) ==="
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 \
  notebooks/04_audit_module.ipynb

if [[ $FAST -eq 0 ]]; then
echo "=== [5/8] Legacy known-feature injection harness (original submission) -- slow step ==="
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=3600 \
  notebooks/05_injection_harness.ipynb
else
echo "=== [5/8] skipped (--fast) ==="
fi

echo "=== [6/8] Allocation-impact experiment (C3) ==="
python scripts/06_c3_allocation_impact.py

echo "=== [7/8] Robustness checks: weights matrix, scale, SHAP background (C3) ==="
python scripts/07_c3_robustness.py

echo "=== [8/8] Robustness to outcome variable and areal unit / MAUP ==="
python scripts/08_robustness_outcome_and_maup.py

echo "=== Revision analyses (scripts 09-18) ==="
python scripts/09_revision_statistic_and_controls.py
python scripts/10_revision_spatial_models.py
if [[ $FAST -eq 0 ]]; then
  python scripts/11_revision_blind_injection.py     # ~45 min on two cores
else
  echo "    script 11 skipped (--fast)"
fi
python scripts/12_revision_figures_tables.py
python scripts/13_revision_flowchart.py
python scripts/14_revision_table4_fig4_table7.py
if [[ -f outputs/rev_blind_injection_results.csv ]]; then python scripts/15_revision_injection_analysis.py; fi
python scripts/16_revision_reproduce_tables_3_4_9.py
python scripts/17_revision_figures_600dpi.py
python scripts/18_revision_gistar_comparison.py

echo ""
echo "Done. All tables and figures are in outputs/."
