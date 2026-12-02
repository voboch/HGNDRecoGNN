#!/usr/bin/env python3
"""Verify the integrity of one completed BmnRoot CSV export."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

try:
    from .export_bmn_response import EVENT_FIELDS, HIT_FIELDS, LINK_FIELDS, POINT_FIELDS, TRACK_FIELDS, sha
except ImportError:
    from export_bmn_response import EVENT_FIELDS, HIT_FIELDS, LINK_FIELDS, POINT_FIELDS, TRACK_FIELDS, sha


TABLES = {
    "events": EVENT_FIELDS,
    "tracks": TRACK_FIELDS,
    "points": POINT_FIELDS,
    "hits": HIT_FIELDS,
    "links": LINK_FIELDS,
}
CLOCK = {field for field in EVENT_FIELDS if field.startswith("EventTime")}
FAMILIES = {
    "surface": "NSurfacePoints",
    "tof400": "NTOF400Points",
    "tof700": "NTOF700Points",
    "tracking": "NTrackingPoints",
}


def read_table(path, table, content, expected_count):
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        expected = set(TABLES[table])
        allowed = [expected]
        if table == "events":
            allowed.append(expected - CLOCK)
        if table == "points":
            allowed.append(expected - {"DirectionId"})
        if set(fields) not in allowed or len(fields) != len(set(fields)):
            raise ValueError(f"{table}: unexpected header")
        rows = list(reader)
    if len(rows) != expected_count or any(
        None in row or None in row.values() or row["content"] != content for row in rows
    ):
        raise ValueError(f"{table}: row count, width or content differs from manifest")
    return rows


def index(rows, columns, event_count, name):
    records = {}
    for row in rows:
        key = tuple(int(row[column]) for column in columns)
        if key in records or not 0 <= key[0] < event_count or min(key) < 0:
            raise ValueError(f"{name}: duplicate or invalid key {key}")
        records[key] = row
    return records


def verify(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["state"] != "complete" or manifest["schema"] != "bmn-response-export-v1":
        raise ValueError("A complete bmn-response-export-v1 manifest is required")
    if next(directory.glob("*.part"), None) or (directory / "failure.json").exists():
        raise ValueError("Unfinished response export")
    if set(manifest["files"]) != {f"{name}.csv.gz" for name in TABLES}:
        raise ValueError("Expected five CSV tables")
    tables = {}
    for name in TABLES:
        path = directory / f"{name}.csv.gz"
        pin = manifest["files"][path.name]
        if path.stat().st_size != pin["bytes"] or sha(path) != pin["sha256"]:
            raise ValueError(f"{name}: file identity differs from manifest")
        tables[name] = read_table(path, name, manifest["content"], manifest["counts"][name])

    events = tables["events"]
    event_count = manifest["entries_processed"]
    if len(events) != event_count or [int(row["Row"]) for row in events] != list(range(event_count)):
        raise ValueError("Incomplete ordered event ledger, including events with zero hits")
    span = min(manifest["registered_processed_span"], event_count)
    if manifest["analysis_events_processed"] != span or any(
        int(row["InAnalysisSpan"]) != (i < span) for i, row in enumerate(events)
    ):
        raise ValueError("Analysis span does not agree with the event ledger")

    tracks = index(tables["tracks"], ("Row", "Id"), event_count, "tracks")
    hits = index(tables["hits"], ("Row", "Instance"), event_count, "hits")
    links = index(tables["links"], ("Row", "Instance", "LinkOrdinal"), event_count, "links")
    points = {}
    collections = manifest["selected_collections"]
    for row in tables["points"]:
        event, point_id, track = (int(row[name]) for name in ("Row", "PointId", "Id"))
        family, name = row["collection"].split(":", 1)
        key = (event, family, name, point_id)
        if key in points or point_id < 0 or name not in collections.get(family, ()) or (event, track) not in tracks:
            raise ValueError(f"points: duplicate or unresolved key {key}")
        points[key] = track
    surface_points = {(event, point): track for (event, family, _, point), track in points.items()
                      if family == "surface"}
    unresolved = Counter()
    for (event, hit, ordinal), row in links.items():
        if (event, hit) not in hits:
            raise ValueError(f"links: unknown hit {(event, hit, ordinal)}")
        point, track = int(row["SurfacePointId"]), int(row["Id"])
        if point == track == -1:
            unresolved[int(row["Type"])] += 1
        elif point < 0 or point != int(row["Index"]) or surface_points.get((event, point)) != track:
            raise ValueError(f"links: unresolved surface target {(event, hit, ordinal)}")

    ntracks = Counter(event for event, _ in tracks)
    nhits = Counter(event for event, _ in hits)
    npoints = Counter((event, family) for event, family, _, _ in points)
    for event, row in enumerate(events):
        if int(row["NTracks"]) != ntracks[event]:
            raise ValueError(f"Row {event}: track count differs")
        # A ROOT event can have no bound HGND object. Its exporter sentinel is -1.
        if int(row["NHits"]) != nhits[event] and not (int(row["NHits"]) == -1 and not nhits[event]):
            raise ValueError(f"Row {event}: hit count differs")
        for family, field in FAMILIES.items():
            expected = npoints[event, family] if collections[family] else -1
            if int(row[field]) != expected:
                raise ValueError(f"Row {event}: {family} collection count differs")

    clocks = Counter(row.get("EventTimeStatus", "legacy_clock_unavailable") for row in events)
    if "event_clock_counts" in manifest and clocks != manifest["event_clock_counts"]:
        raise ValueError("Event clock inventory differs from manifest")
    return dict(content=manifest["content"], export_integrity="passed",
                manifest_sha256=sha(manifest_path), events=event_count,
                counts=manifest["counts"], events_without_bound_hgnd=sum(int(row["NHits"]) == -1 for row in events),
                event_clock_counts=dict(clocks), non_surface_links_by_type=dict(unresolved),
                first_entry="pending_production_check", prompt_timing="pending_production_check",
                generator_independence="pending_provenance_check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="directory containing manifest.json and five CSVs")
    args = parser.parse_args()
    print(json.dumps(verify(args.export), indent=2))
