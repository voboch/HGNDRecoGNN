#!/usr/bin/env bash
# Run the four-file DST pilot with the experiment and BmnRoot environments.

set -e

kit_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bmn_env=${BMN_ENV_SH:-/scratch2/vboch/env.sh}
export BMNROOT_CONFIG=${BMNROOT_CONFIG:-/scratch2/vboch/bmnroot/build/config.sh}
ndet_build=${BMN_NDET_BUILD:-/scratch2/vboch/HGND/build_copy}
ndet_library="$ndet_build/lib/libNdet.so"

source "$bmn_env"
source "$BMNROOT_CONFIG"
export LD_LIBRARY_PATH="$ndet_build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
hash -r
python=$(command -v python3)
"$python" -B - "$ndet_library" <<'PYTHON'
import sys
print("Python:", sys.executable, flush=True)
import ROOT
print("ROOT:", ROOT.gROOT.GetVersion(), ROOT.__file__, flush=True)
library = sys.argv[1]
if ROOT.gSystem.Load(library) < 0:
    raise SystemExit(f"Cannot load {library}")
name = "BmnNdetSurfacePoint"
dictionary = ROOT.TClass.GetClass(name)
if not dictionary or not dictionary.IsLoaded():
    raise SystemExit(f"{library} did not provide the {name} dictionary")
print("Surface point dictionary:", library, dictionary.GetClassVersion(), dictionary.GetCheckSum(), flush=True)
PYTHON

cd "$kit_dir"
exec "$python" -B scripts/run_bmn_response_export.py \
  --manifest reports/response_export_20261118/input_bmndst_response_pilot_20261202.json \
  --config reports/response_export_20261118/branch_map_dst_pilot_20261202.json \
  --load-lib "$ndet_library" \
  --max-events 100 --keep-going \
  --output /scratch2/vboch/data/response_bmnsim_20261201/dst_cells_pilot_v2_20261202
