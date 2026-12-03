#!/usr/bin/env python3
"""Export reconstructed TOF hit references for the accepted DST pilot rows."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

from export_bmn_response import open_input, tree_object


WALLS = {"tof400": "BmnTof400Hit", "tof700": "BmnTof700Hit"}


def hit_reference(hit):
    if not hit:
        return {"point": -1, "linked_points": None, "linked_tracks": None, "time": None}
    time = float(hit.GetTimeStamp())
    return {
        "point": int(hit.GetRefIndex()),
        "linked_points": None,
        "linked_tracks": None,
        "time": time if math.isfinite(time) else None,
    }


def export_hits(manifest_path, library):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest["state"] != "complete" or manifest["entries_processed"] != 100:
        raise ValueError(f"{manifest_path}: expected a completed 100-row DST pilot")
    path = Path(manifest["input"])
    info = path.stat()
    if (info.st_size, info.st_mtime_ns) != (manifest["input_bytes"], manifest["input_mtime_ns"]):
        raise ValueError(f"{path}: input differs from the accepted DST")
    print(f"Opening accepted DST: {path.name}", file=sys.stderr, flush=True)
    tof_library = str(Path(library).with_name("libTOF1.so"))
    root, source, tree = open_input(SimpleNamespace(
        input=path, tree=manifest["tree"], load_lib=[library, tof_library], root_init=None,
    ))
    try:
        if tree.GetEntries() != manifest["entries_in_file"]:
            raise ValueError(f"{path}: original tree count differs")
        hit_class = root.TClass.GetClass("BmnTofHit")
        if not hit_class or not hit_class.IsLoaded():
            raise ValueError(f"{tof_library} did not provide the BmnTofHit dictionary")
        active = {wall: branch for wall, branch in WALLS.items() if tree.GetBranch(branch)}
        if not active:
            raise ValueError(f"{path}: no reconstructed TOF hit branches")
        tree.SetBranchStatus("*", 0)
        for branch in active.values():
            tree.SetBranchStatus(f"{branch}*", 1)
        print(f"Reading only these TOF branches: {list(active.values())}", file=sys.stderr, flush=True)
        rows = []
        for row in range(manifest["entries_processed"]):
            if tree.GetEntry(row) <= 0:
                raise ValueError(f"{path}: could not read row {row}")
            entry = {"Row": row}
            for wall, branch in WALLS.items():
                hits = tree_object(tree, (branch,)) if wall in active else None
                if hits is None:
                    entry[wall] = None
                else:
                    entry[wall] = [hit_reference(hits.At(i)) for i in range(hits.GetEntriesFast())]
            rows.append(entry)
    finally:
        source.Close()
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
        raise ValueError(f"{path}: input changed during hit inspection")
    return {
        "content": manifest["content"],
        "dst_manifest_sha256": sha256(raw).hexdigest(),
        "merged_contributions_inspected": False,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dst-export-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--load-lib", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Existing output retained: {args.output}")
    inputs = json.loads(args.inputs.read_bytes())
    result = {
        "state": "complete",
        "scope": "The stored TOF hit reference identifies its primary MC point after joining to paired transport. FairLink contributors of merged hits were not read.",
        "exports": [export_hits(args.dst_export_root / item["content"] / "manifest.json", args.load_lib)
                    for item in inputs],
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
