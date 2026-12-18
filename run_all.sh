#!/usr/bin/env bash
# Runs the full revision pipeline in order. Every step skips work that is
# already finished, so the script can be stopped and restarted.
# Usage:  bash run_all.sh            (from inside the repository folder)
# Data:   GTN_DATA_ROOT=/path/to/processed_labelled_dataset bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

$PY 00_check_environment.py
$PY 01_build_cache.py
$PY 02_make_splits.py
$PY 10_tune_hyperparameters.py        # optional but recommended (fair baselines)
$PY 11_train_main.py
$PY 12_main_results.py
$PY 20_ablation_graph.py
$PY 30_cross_dataset.py
# External data (run 31 once per dataset first, then 01 + 02 again):
#   $PY 31_prepare_external.py --name UCSF_PDGM --source BraTS --external --images "..." --masks "..." --out ...
#   $PY 01_build_cache.py --datasets UCSF_PDGM
#   $PY tools/reorient_cache.py --dataset UCSF_PDGM --reference BraTS
#   $PY 02_make_splits.py
if [ -f outputs/datasets.json ]; then $PY 32_external_validation.py; fi
$PY 33_domain_gap.py
$PY 34_stratified_errors.py
$PY 35_tracking_protocol.py           # TrackRAD with the first-frame outline given
$PY 40_node_masking.py
$PY 41_channel_importance.py
$PY 50_efficiency.py
$PY 60_figures.py
$PY 61_qualitative.py
$PY 70_make_tables.py
$PY 71_make_paper_macros.py
echo "All done. Read outputs/RESULTS_SUMMARY.md"
