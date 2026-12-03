#!/usr/bin/env python3
"""Export reconstructed TOF hit references for the accepted DST pilot rows."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

from export_bmn_response import open_input, tree_object


WALLS = {"tof400": "BmnTof400Hit", "tof700": "BmnTof700Hit"}


def hit_reference(hit):
    refs = {1: set(), 2: set()}
    for ordinal in range(hit.GetNLinks()):
        link = hit.GetLink(ordinal)
        kind = int(link.GetType())
        if kind in refs:
            refs[kind].add(int(link.GetIndex()))
    time = float(hit.GetTimeStamp())
    return {
        "point": int(hit.GetRefIndex()),
        "linked_points": sorted(refs[1]),
        "linked_tracks": sorted(refs[2]),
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
    _, source, tree = open_input(SimpleNamespace(
        input=path, tree=manifest["tree"], load_lib=[library], root_init=None,
    ))
    try:
        if tree.GetEntries() != manifest["entries_in_file"]:
            raise ValueError(f"{path}: original tree count differs")
        rows = []
        for row in range(manifest["entries_processed"]):
            if tree.GetEntry(row) <= 0:
                raise ValueError(f"{path}: could not read row {row}")
            entry = {"Row": row}
            for wall, branch in WALLS.items():
                hits = tree_object(tree, (branch,))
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
        "scope": "Stored DST hits only. Point and track references require validation against paired transport.",
        "exports": [export_hits(args.dst_export_root / item["content"] / "manifest.json", args.load_lib)
                    for item in inputs],
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
