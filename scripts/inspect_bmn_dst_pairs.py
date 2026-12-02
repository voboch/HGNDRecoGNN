#!/usr/bin/env python3
"""Probe paired transport and DST files without converting events."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace


PRIMARY_FIELDS = ("GetPx", "GetPy", "GetPz", "GetStartX", "GetStartY", "GetStartZ")
LINK_TYPES = ("SurfaceMCPointCrossThr", "SurfaceMCTrack", "SurfaceMCTrackV2",
              "MCPoint", "MCTrack", "VacWallPoint")


def primary_signature(tracks):
    if tracks is None:
        return None
    records = []
    for i in range(tracks.GetEntriesFast()):
        track = tracks.At(i)
        if not track or not callable(getattr(track, "GetMotherId", None)):
            return None
        if track.GetMotherId() == -1:
            values = tuple(float(getattr(track, field)()) for field in PRIMARY_FIELDS)
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Invalid primary kinematics at track {i}")
            records.append((int(track.GetPdgCode()), *(v if v else 0. for v in values)))
    return tuple(sorted(records))


def branch_names(tree):
    return {branch.GetName(): branch.GetClassName() for branch in tree.GetListOfBranches()}


def inspect_pair(pair, api, samples):
    def open_tree(role):
        return api.open_input(SimpleNamespace(input=Path(pair[role]), tree="auto",
                                              load_lib=[], root_init=None))

    root, transport_file, transport = open_tree("transport")
    try:
        _, dst_file, dst = open_tree("dst")
        try:
            entries = {"transport": int(transport.GetEntries()), "dst": int(dst.GetEntries())}
            extent = min(entries.values())
            n = min(samples, extent)
            indices = [i * (extent - 1) // max(1, n - 1) for i in range(n)]
            primaries, cells, types, point_counts = Counter(), Counter(), Counter(), Counter()
            index_ranges = {}
            for entry in indices:
                if transport.GetEntry(entry) <= 0 or dst.GetEntry(entry) <= 0:
                    raise ValueError(f"Cannot read both trees at entry {entry}")
                before = primary_signature(api.mc_array(transport))
                after = primary_signature(api.mc_array(dst))
                if before is None or after is None:
                    primaries["unavailable"] += 1
                elif not before and not after:
                    primaries["both_empty"] += 1
                else:
                    primaries["exact_match" if before == after else "different"] += 1
                for role, tree in (("transport", transport), ("dst", dst)):
                    points = api.tree_object(tree, ("NdetSurfacePoint",))
                    if points is not None:
                        point_counts[role] += int(points.GetEntriesFast())
                event = api.tree_object(dst, ("NdetEvent", "NdetEvent."))
                if not callable(getattr(event, "GetCells", None)):
                    cells["events_without_bound_cells"] += 1
                    continue
                array = event.GetCells()
                if not callable(getattr(array, "GetEntriesFast", None)):
                    cells["events_without_bound_cells"] += 1
                    continue
                cells["events_with_bound_cells"] += 1
                cells["cells"] += int(array.GetEntriesFast())
                for i in range(array.GetEntriesFast()):
                    cell = array.At(i)
                    if float(cell.GetSignal()) > 0:
                        cells["positive_cells"] += 1
                    for j in range(cell.GetNLinks()):
                        link = cell.GetLink(j)
                        kind, target = int(link.GetType()), int(link.GetIndex())
                        types[kind] += 1
                        lo, hi = index_ranges.get(kind, (target, target))
                        index_ranges[kind] = (min(lo, target), max(hi, target))
            dictionary = getattr(getattr(root, "BmnNdetCell", None), "LinkType", None)
            enum = {key: int(getattr(dictionary, key)) for key in LINK_TYPES if hasattr(dictionary, key)}
            stored = {str(s.GetClassVersion()): int(s.GetCheckSum())
                      for s in dst_file.GetStreamerInfoList()
                      if s.GetName() == "BmnNdetCell"}
            return dict(pair, trees={"transport": transport.GetName(), "dst": dst.GetName()},
                        branches={"transport": branch_names(transport), "dst": branch_names(dst)},
                        entries=entries, sampled_rows=indices, primary_comparison=dict(primaries),
                        dst_cells=dict(cells), dst_link_type_counts=dict(types),
                        dst_link_index_ranges=index_ranges, runtime_cell_link_enum=enum,
                        dst_cell_streamer_checksums=stored, sampled_surface_points=dict(point_counts))
        finally:
            dst_file.Close()
    finally:
        transport_file.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path, help="directory of the verified response export kit")
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=20, help="rows per file pair, uniformly spaced")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.output.exists():
        parser.error(f"Existing output retained: {args.output}")
    raw = args.pairs.read_bytes()
    pairs = json.loads(raw)
    if not pairs or len({p["key"] for p in pairs}) != len(pairs):
        parser.error("Expected nonempty pairs with distinct keys")
    sys.path.insert(0, str(args.kit.resolve() / "scripts"))
    import export_bmn_response as api

    result = {
        "state": "inspected",
        "pairs_sha256": sha256(raw).hexdigest(),
        "probe_sha256": api.sha(Path(__file__)),
        "bmnroot_config": os.environ.get("BMNROOT_CONFIG"),
        "scope": "Schema and sampled row comparison. Full event alignment and link semantics require separate verification.",
        "pairs": [inspect_pair(pair, api, args.samples) for pair in pairs],
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
