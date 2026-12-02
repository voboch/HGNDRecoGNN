#!/usr/bin/env bash
# Run the four-file DST pilot with the experiment and BmnRoot environments.

set -e

kit_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bmn_env=${BMN_ENV_SH:-/scratch2/vboch/env.sh}
export BMNROOT_CONFIG=${BMNROOT_CONFIG:-/scratch2/vboch/bmnroot/build/config.sh}

source "$bmn_env"
source "$BMNROOT_CONFIG"
hash -r
python=$(command -v python3)
"$python" -B -c 'import sys; print("Python:", sys.executable, flush=True); import ROOT; print("ROOT:", ROOT.gROOT.GetVersion(), ROOT.__file__)'

cd "$kit_dir"
exec "$python" -B scripts/run_bmn_response_export.py \
  --manifest reports/response_export_20261118/input_bmndst_response_pilot_20261202.json \
  --config reports/response_export_20261118/branch_map_dst_pilot_20261202.json \
  --max-events 100 --keep-going \
  --output /scratch2/vboch/data/response_bmnsim_20261201/dst_cells_pilot_20261202
