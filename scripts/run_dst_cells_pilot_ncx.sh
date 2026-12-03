#!/usr/bin/env bash
# Launch BM@N simulation inventories and response exports on NCX.

set -e

kit_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bmn_env=${BMN_ENV_SH:-/scratch2/vboch/env.sh}
export BMNROOT_CONFIG=${BMNROOT_CONFIG:-/scratch2/vboch/bmnroot/build/config.sh}
ndet_build=${BMN_NDET_BUILD:-/scratch2/vboch/HGND/build_copy}
ndet_library="$ndet_build/lib/libNdet.so"
reports=reports/response_export_20261118
output_root=/scratch2/vboch/data/response_bmnsim_20261201
case "${1:-dst}" in
    dst)
        manifest="$reports/input_bmndst_response_pilot_20261202.json"
        branch_map="$reports/branch_map_dst_pilot_20261202.json"
        output="$output_root/dst_cells_pilot_v2_20261202"
        ;;
    transport)
        manifest="$reports/input_bmnsim_pilot_ncx.json"
        branch_map="$reports/branch_map_transport_pilot_20261202.json"
        output="$output_root/transport_pilot_v2_20261203"
        ;;
    transport-available)
        manifest="$reports/input_bmnsim_pilot_available_20261203.json"
        branch_map="$reports/branch_map_transport_pilot_20261202.json"
        output="$output_root/transport_pilot_available_20261203"
        ;;
    tof|simulation-plan|simulation-full-plan|simulation-run)
        ;;
    *)
        echo "Usage: $0 [dst|transport|transport-available|tof|simulation-plan|simulation-full-plan|simulation-run]" >&2
        exit 2
        ;;
esac

source "$bmn_env"
source "$BMNROOT_CONFIG"
export LD_LIBRARY_PATH="$ndet_build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
hash -r
python=$(command -v python3)
case "${1:-}" in
    simulation-plan|simulation-full-plan)
        mode=${1#simulation-}
        shift
        exec "$python" -B "$kit_dir/scripts/run_bmn_simulation_pairs.py" "$mode" "$@"
        ;;
esac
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
if [[ "${1:-}" == simulation-run ]]; then
    shift
    exec "$python" -B scripts/run_bmn_simulation_pairs.py run --load-lib "$ndet_library" "$@"
fi
if [[ "${1:-}" == tof ]]; then
    exec "$python" -B scripts/export_bmn_tof_pilot.py \
      --dst-export-root "$output_root/dst_cells_pilot_v2_20261202" \
      --inputs "$reports/input_bmndst_response_pilot_20261202.json" \
      --load-lib "$ndet_library" \
      --output "$output_root/dst_tof_hits_pilot_v3_20261203.json"
fi
exec "$python" -B scripts/run_bmn_response_export.py \
  --manifest "$manifest" \
  --config "$branch_map" \
  --load-lib "$ndet_library" \
  --max-events 100 --keep-going \
  --output "$output"
