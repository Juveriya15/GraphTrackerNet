#!/usr/bin/env bash
# Checks that every script runs end to end, on a tiny synthetic dataset, in
# quick mode (2 epochs, 1 seed). Takes a few minutes on a CPU. The numbers it
# produces are meaningless; it only proves the code works.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
TMP=${SMOKE_DIR:-/tmp/gtn_smoke}
rm -rf "$TMP"
export GTN_DATA_ROOT="$TMP/data" GTN_WORK_ROOT="$TMP/work" GTN_IMG_SIZE=64 GTN_QUICK=1 GTN_WORKERS=0
$PY tools/make_synthetic_data.py --out "$GTN_DATA_ROOT"
mkdir -p "$TMP/ext"; cp "$GTN_DATA_ROOT"/BraTS20_Training_00[1-6]_* "$TMP/ext/" 2>/dev/null || true
$PY 00_check_environment.py
$PY 01_build_cache.py
$PY 02_make_splits.py
$PY 10_tune_hyperparameters.py --models D_Full CNN
$PY 11_train_main.py
$PY 12_main_results.py
$PY 20_ablation_graph.py
$PY 30_cross_dataset.py
$PY - <<'PYEOF'
import sys; sys.path.insert(0, ".")
import config as C
C.register_dataset("BraTS_copy", {"root": "%s/ext", "pattern": "BraTS20_*_img_proc.mha", "temporal": False,
                                  "source": "BraTS", "label": "copy", "role": "external"})
PYEOF
sed -i "s#%s/ext#$TMP/ext#" "$GTN_WORK_ROOT/datasets.json"
$PY 01_build_cache.py --datasets BraTS_copy
$PY 02_make_splits.py
$PY 32_external_validation.py
$PY 33_domain_gap.py
$PY 34_stratified_errors.py
$PY 40_node_masking.py
$PY 41_channel_importance.py
$PY 50_efficiency.py
$PY 60_figures.py
$PY 61_qualitative.py
$PY 70_make_tables.py
$PY 71_make_paper_macros.py
echo "SMOKE TEST PASSED"
