#!/usr/bin/env python3
"""Verify event and surface identity and audit HGND and TOF references."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import gzip
from itertools import zip_longest
import json
from pathlib import Path

from verify_bmn_response_export import verify


TRACK_IDENTITY = ("Row", "Id", "MotherId", "PrimaryAncestorId", "PDG", "Mass", "Ekin",
                  "Px", "Py", "Pz", "vX", "vY", "vZ")
POINT_IDENTITY = ("Id", "ArmId", "PlaneId", "X_cm", "Y_cm", "Z_cm", "Px_GeV",
                  "Py_GeV", "Pz_GeV", "Time_ns")


@contextmanager
def rows(directory, table):
    with gzip.open(directory / (table + ".csv.gz"), "rt", newline="") as stream:
        yield csv.DictReader(stream)


def load_rows(directory, table):
    with rows(directory, table) as records:
        return list(records)


def wall_protons(points, hits, proton_ids):
    if hits is None:
        return None, {"status": "branch_unavailable"}
    owners, merged = set(), set()
    unresolved = 0
    for hit in hits:
        owner = points.get(hit["point"])
        refs = set(hit["linked_points"] or ())
        linked = set(hit["linked_tracks"] or ())
        if (owner is None or hit["time"] is None or (refs and hit["point"] not in refs)
                or (linked and owner not in linked)):
            unresolved += 1
            continue
        owners.add(owner)
        if refs and all(i in points for i in refs):
            merged.update({points[i] for i in refs} & linked)
    stats = {"status": "checked", "hits": len(hits), "unresolved": unresolved,
             "primary_protons_with_hit": len(owners & proton_ids),
             "additional_merged_primary_protons": len((merged - owners) & proton_ids)}
    return owners & proton_ids, stats


def compare_pair(dst, transport, tof):
    dst_receipt, transport_receipt = verify(dst), verify(transport)
    if dst_receipt["content"] != transport_receipt["content"]:
        raise ValueError(f"{dst}: content differs from paired transport")
    if dst_receipt["events"] != transport_receipt["events"] or dst_receipt["events"] != 100:
        raise ValueError(f"{dst}: expected 100 events on each side")
    protons = defaultdict(set)
    particle_ids = {}
    with rows(dst, "tracks") as left, rows(transport, "tracks") as right:
        for a, b in zip_longest(left, right):
            if a is None or b is None or any(a[k] != b[k] for k in TRACK_IDENTITY):
                raise ValueError(f"{dst}: first track mismatch: {a}, {b}")
            row, track = int(a["Row"]), int(a["Id"])
            particle_ids[row, track] = int(a["PDG"])
            if a["PDG"] == "2212" and a["MotherId"] == "-1":
                protons[row].add(track)

    dst_points, transport_points = (load_rows(d, "points") for d in (dst, transport))
    a, b = ({(p["Row"], p["PointId"]): p for p in points
             if p["collection"] == "surface:NdetSurfacePoint"}
            for points in (dst_points, transport_points))
    if a.keys() != b.keys() or any(a[k][f] != b[k][f] for k in a for f in POINT_IDENTITY):
        raise ValueError(f"{dst}: HGND surface points differ")
    directions = Counter(int(p["DirectionId"]) for p in b.values())
    if set(directions) - {0, 1, 2}:
        raise ValueError(f"{dst}: unexpected raw surface direction {directions}")
    crossing = defaultdict(list)
    for p in b.values():
        crossing[p["Row"], p["Id"]].append(p)

    hits = {(h["Row"], h["Instance"]): h for h in load_rows(dst, "hits")}
    exceptional_links = []
    linked_directions = Counter()
    first_outside = Counter()
    for link in load_rows(dst, "links"):
        if link["Type"] != "6":
            continue
        point = b[link["Row"], link["SurfacePointId"]]
        hit = hits[link["Row"], link["Instance"]]
        direction = int(point["DirectionId"])
        linked_directions[direction] += 1
        delay = float(hit["fTime"]) - float(point["Time_ns"])
        ordered = sorted(crossing[link["Row"], point["Id"]], key=lambda p: float(p["Time_ns"]))
        inward = [p for p in ordered if int(p["DirectionId"]) == 2]
        if not inward:
            order_status = "no_recorded_outside_to_inside_point"
        elif len(inward) > 1 and float(inward[0]["Time_ns"]) == float(inward[1]["Time_ns"]):
            order_status = "tied_first_outside_to_inside_points"
        else:
            order_status = ("first_recorded_outside_to_inside" if inward[0]["PointId"] == point["PointId"]
                            else "other_point")
        first_outside[order_status] += 1
        if delay < 0 or int(hit["DetectorId"]) != int(point["ArmId"]) or order_status != "first_recorded_outside_to_inside":
            exceptional_links.append({
                "row": int(link["Row"]), "cell": int(link["Instance"]), "cell_arm": int(hit["DetectorId"]),
                "cell_time": float(hit["fTime"]), "point_time_difference": delay,
                "track": int(point["Id"]), "pdg": particle_ids[int(link["Row"]), int(point["Id"])],
                "linked_point": int(point["PointId"]), "link_order": order_status, "crossings": [
                    {field: p[field] for field in ("PointId", "ArmId", "PlaneId", "DirectionId", "Time_ns")}
                    for p in ordered
                ],
            })

    acceptance = None
    if tof is not None:
        if tof["dst_manifest_sha256"] != dst_receipt["manifest_sha256"]:
            raise ValueError(f"{dst}: TOF hit references bind a different manifest")
        hit_rows = tof["rows"]
        if [r["Row"] for r in hit_rows] != list(range(100)):
            raise ValueError(f"{dst}: TOF hit rows are incomplete")
        tof_points = defaultdict(dict)
        for p in transport_points:
            family = p["collection"].split(":", 1)[0]
            if family in ("tof400", "tof700"):
                tof_points[int(p["Row"]), family][int(p["PointId"])] = int(p["Id"])
        totals = defaultdict(Counter)
        selected = []
        for event in hit_rows:
            r = event["Row"]
            both_walls = set()
            for wall in ("tof400", "tof700"):
                owners, stats = wall_protons(tof_points[r, wall], event[wall], protons[r])
                if owners is None:
                    totals[wall]["unavailable_events"] += 1
                else:
                    for field in ("hits", "unresolved", "primary_protons_with_hit", "additional_merged_primary_protons"):
                        totals[wall][field] += stats[field]
                    both_walls.update(owners)
            selected.extend((r, track) for track in sorted(both_walls))
        acceptance = {"primary_protons": sum(len(ids) for ids in protons.values()), "by_wall": totals,
                      "primary_protons_with_any_verified_tof_hit": len(selected),
                      "selected_row_track_keys": selected,
                      "unresolved_hits_remain_unknown": True}
        if not tof.get("merged_contributions_inspected", True):
            acceptance["merged_contributions"] = None
            for counts in totals.values():
                counts.pop("additional_merged_primary_protons", None)

    events = load_rows(transport, "events")
    clocks = Counter((r["EventTimeStatus"], r["EventTimeRaw"], r["EventTimeUnit"]) for r in events)
    return {
        "content": dst_receipt["content"], "events_with_exact_exported_tracks": 100,
        "tracks": len(particle_ids), "matched_surface_points": len(b), "direction_counts": directions,
        "type6_direction_counts": linked_directions, "type6_crossing_order": first_outside,
        "exceptional_type6_links": exceptional_links,
        "event_clock_counts": [{"status": k[0], "raw": k[1], "unit": k[2], "count": n}
                               for k, n in sorted(clocks.items())],
        "dst": dst_receipt, "transport": transport_receipt, "tof_hit_acceptance": acceptance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tof", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Existing output retained: {args.output}")
    inputs = json.loads(args.inputs.read_bytes())
    tof = {}
    if args.tof:
        tof = {r["content"]: r for r in json.loads(args.tof.read_bytes())["exports"]}
    results = [compare_pair(args.dst / r["content"], args.transport / r["content"],
                            tof[r["content"]] if args.tof else None) for r in inputs]
    with args.output.open("x") as stream:
        json.dump({"state": "complete", "pairs": results}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
