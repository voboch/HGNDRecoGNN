#!/usr/bin/env python3
"""Select MC proton transport reach in the neutron analysis rapidity bins."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

NUCLEON_MASS_GEV = 0.9382720813


def sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reached(ids, available):
    return pd.Series(0 if available else -1, index=ids, dtype="int8")


def union_known(a, b):
    """Three-state OR. A known hit is sufficient; absent collections stay unknown."""
    return np.where((a == 1) | (b == 1), 1, np.where((a == 0) & (b == 0), 0, -1))


def select(args):
    manifest_path = args.input / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["state"] != "complete"
        or manifest["schema"] != "bmn-response-export-v1"
    ):
        raise ValueError("A complete response export is required")
    for name, pin in manifest["files"].items():
        if sha(args.input / name) != pin["sha256"]:
            raise ValueError(f"Export changed: {name}")
    reference = json.loads(args.rapidity_grid.read_bytes())
    edges = np.asarray(reference["y_nn_cm_edges"], dtype=float)
    if len(edges) < 2 or not (np.diff(edges) > 0).all() or not np.isfinite(edges).all():
        raise ValueError("Invalid shared rapidity grid")
    # Equal-mass fixed-target NN convention, recalculated for the new beam.
    shift = math.acosh(1 + args.beam_kinetic / NUCLEON_MASS_GEV) / 2
    tracks = pd.read_csv(args.input / "tracks.csv.gz", dtype={"content": str})
    events = pd.read_csv(args.input / "events.csv.gz", dtype={"content": str})
    key = ["content", "Row", "Id"]
    if tracks.duplicated(key).any() or events.duplicated(["content", "Row"]).any():
        raise ValueError("Duplicate event or MC track key")
    if not np.array_equal(events.Row, np.arange(manifest["entries_processed"])):
        raise ValueError("Incomplete zero-event ledger")
    analysis_span = min(
        manifest.get("registered_processed_span", manifest["entries_processed"]),
        manifest["entries_processed"],
    )
    expected_analysis_mask = events.Row < analysis_span
    if "InAnalysisSpan" in events and not np.array_equal(
        events.InAnalysisSpan, expected_analysis_mask
    ):
        raise ValueError("Legacy analysis-span mask changed")
    events["InAnalysisSpan"] = expected_analysis_mask.astype("int8")
    if set(events.content) != {manifest["content"]} or len(tracks) != int(
        events.NTracks.sum()
    ):
        raise ValueError("Event/track inventory mismatch")
    event_ids = set(events.Row)
    if not set(tracks.Row).issubset(event_ids):
        raise ValueError("Track outside event ledger")
    primaries = tracks.loc[tracks.MotherId.eq(-1) & tracks.PDG.eq(2212)].copy()
    if len(primaries) != int(events.NPrimaryProtons.sum()):
        raise ValueError("Primary proton census mismatch")
    if not np.isfinite(primaries[["E", "Px", "Py", "Pz", "Mass"]]).all(axis=None):
        raise ValueError("Invalid proton four-momentum")
    if not (primaries.E > primaries.Pz.abs()).all():
        raise ValueError("Undefined proton rapidity")
    primaries["y_nn_cm"] = (
        0.5 * np.log((primaries.E + primaries.Pz) / (primaries.E - primaries.Pz))
        - shift
    )
    primaries["pT_GeV"] = np.hypot(primaries.Px, primaries.Py)
    primaries["y_bin"] = np.searchsorted(edges, primaries.y_nn_cm, side="right") - 1
    primaries["in_shared_y"] = (primaries.y_nn_cm >= edges[0]) & (
        primaries.y_nn_cm < edges[-1]
    )
    primaries["in_analysis_span"] = primaries.Row < analysis_span
    eligible = primaries.in_analysis_span & primaries.in_shared_y
    # Rapidity is shared. No HGND-ray restriction is applied to charged tracks.
    # Each transported primary is counted once per detector, regardless of points.
    proton_keys = pd.MultiIndex.from_frame(primaries[key])
    reach = {
        name: reached(proton_keys, bool(manifest["selected_collections"][name]))
        for name in ("tof400", "tof700", "tracking")
    }
    descendant = {
        name: reached(proton_keys, bool(manifest["selected_collections"][name]))
        for name in ("tof400", "tof700", "tracking")
    }
    all_tracks = tracks.set_index(key, verify_integrity=True)
    for points in pd.read_csv(
        args.input / "points.csv.gz", chunksize=200_000, dtype={"content": str}
    ):
        ids = pd.MultiIndex.from_frame(points[key])
        if (all_tracks.index.get_indexer(ids) < 0).any():
            raise ValueError("Transport point MC key is unresolved")
        for family in reach:
            group = points.loc[points.collection.str.startswith(family + ":")]
            direct_ids = pd.MultiIndex.from_frame(group[key]).unique()
            direct_ids = direct_ids.intersection(proton_keys)
            reach[family].loc[direct_ids] = 1
            objects = all_tracks.reindex(pd.MultiIndex.from_frame(group[key]))
            secondary = objects.MotherId.ge(0)
            ancestor_keys = pd.MultiIndex.from_arrays(
                [
                    objects.index.get_level_values("content")[secondary],
                    objects.index.get_level_values("Row")[secondary],
                    objects.loc[secondary, "PrimaryAncestorId"].to_numpy(),
                ]
            )
            descendant[family].loc[ancestor_keys.unique().intersection(proton_keys)] = 1
    for family in reach:
        primaries[family + "_direct"] = reach[family].to_numpy()
        primaries[family + "_descendant"] = descendant[family].to_numpy()
    primaries["tof_any_direct"] = union_known(
        primaries.tof400_direct, primaries.tof700_direct
    )
    primaries["tracking_and_tof"] = np.where(
        (primaries.tracking_direct == 0) | (primaries.tof_any_direct == 0),
        0,
        np.where(
            (primaries.tracking_direct == 1) & (primaries.tof_any_direct == 1), 1, -1
        ),
    )
    fields = (
        "tof400_direct",
        "tof700_direct",
        "tof_any_direct",
        "tracking_direct",
        "tracking_and_tof",
    )
    chosen = primaries.loc[eligible & primaries.tof_any_direct.eq(1)].copy()
    event_counts = chosen.groupby("Row").size()
    unknown_counts = (
        primaries.loc[eligible & primaries.tof_any_direct.eq(-1)].groupby("Row").size()
    )
    events["n_primary_p_tof_lower_shared_y"] = (
        events.Row.map(event_counts).fillna(0).astype("int64")
    )
    events["n_primary_p_tof_unknown_shared_y"] = (
        events.Row.map(unknown_counts).fillna(0).astype("int64")
    )
    events["n_primary_p_tof_upper_shared_y"] = (
        events.n_primary_p_tof_lower_shared_y + events.n_primary_p_tof_unknown_shared_y
    )
    rows = []
    for index in range(len(edges) - 1):
        group = primaries.loc[eligible & primaries.y_bin.eq(index)]
        row = {
            "y_low": edges[index],
            "y_high": edges[index + 1],
            "generated_primary_protons": len(group),
        }
        for field in fields:
            known = int(group[field].ge(0).sum())
            found = int(group[field].eq(1).sum())
            unknown = len(group) - known
            row[field + "_count"] = found
            row[field + "_unknown"] = unknown
            row[field + "_fraction_lower"] = found / len(group) if len(group) else None
            row[field + "_fraction_upper"] = (
                (found + unknown) / len(group) if len(group) else None
            )
        rows.append(row)
    args.output.mkdir(parents=True, exist_ok=False)
    primaries.to_csv(args.output / "all_primary_protons.csv.gz", index=False)
    chosen.to_csv(args.output / "proton_tof_proxy.csv.gz", index=False)
    events.to_csv(args.output / "events.csv.gz", index=False)
    summary = {
        "state": "complete",
        "scope": "MC primary-proton transported TOF-point reach in shared signed rapidity bins",
        "content": manifest["content"],
        "entries_processed": manifest["entries_processed"],
        "beam_kinetic_GeV_per_nucleon": args.beam_kinetic,
        "y_cm": shift,
        "y_nn_cm_edges": edges.tolist(),
        "events": analysis_span,
        "exported_events": len(events),
        "all_generated_primary_protons": len(primaries),
        "primary_protons_in_shared_y": int(eligible.sum()),
        "selected_tof_proxy": len(chosen),
        "tof_policy": "unique primary MCTrack with direct transport point in TOF400 OR TOF700; wall flags separate",
        "selection_uses_mc": True,
        "registration_efficiency_applied": False,
        "tracking_or_pid_efficiency_applied": False,
        "unknown_flag": -1,
        "bins": rows,
        "input_manifest_sha256": sha(manifest_path),
        "rapidity_grid_sha256": sha(args.rapidity_grid),
        "source_sha256": sha(Path(__file__)),
        "files": {
            p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in args.output.glob("*.csv.gz")
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "events": len(events),
                "primary_protons_in_shared_y": summary["primary_protons_in_shared_y"],
                "selected_tof_proxy": len(chosen),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rapidity-grid", type=Path, required=True)
    parser.add_argument(
        "--beam-kinetic",
        type=float,
        required=True,
        help="Verified kinetic beam energy in GeV per nucleon",
    )
    arguments = parser.parse_args()
    if not math.isfinite(arguments.beam_kinetic) or arguments.beam_kinetic <= 0:
        parser.error("Beam kinetic energy must be finite and positive")
    select(arguments)
