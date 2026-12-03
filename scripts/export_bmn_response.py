#!/usr/bin/env python3
"""Export BmnRoot transport genealogy, HGND crossings and charged-arm reach."""

import argparse
from contextlib import ExitStack
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proton_pid.root_io import mc_array, member, tree_object

KEY = ["content", "Row"]
TRACK_FIELDS = KEY + [
    "Id",
    "MotherId",
    "PrimaryAncestorId",
    "PDG",
    "E",
    "Ekin",
    "Mass",
    "Px",
    "Py",
    "Pz",
    "vX",
    "vY",
    "vZ",
    "StartTime_ns",
    "MCPoints_TOF400",
    "MCPoints_TOF700",
    "MCPoints_GEM",
    "MCPoints_SILICON",
]
POINT_COUNTER_ENUMS = {
    "MCPoints_TOF400": "kTOF1",
    "MCPoints_TOF700": "kTOF",
    "MCPoints_GEM": "kGEM",
    "MCPoints_SILICON": "kSILICON",
}
POINT_FIELDS = KEY + [
    "collection",
    "PointId",
    "Id",
    "DetectorId",
    "StationId",
    "ArmId",
    "PlaneId",
    "DirectionId",
    "X_cm",
    "Y_cm",
    "Z_cm",
    "Px_GeV",
    "Py_GeV",
    "Pz_GeV",
    "Time_ns",
    "Length_cm",
    "ELoss_GeV",
    "EntranceSurface",
    "Inward",
]
HIT_FIELDS = KEY + [
    "Instance",
    "fX",
    "fY",
    "fZ",
    "DetectorId",
    "LayerId",
    "RowId",
    "ColumnId",
    "fTime",
    "fELoss",
]
LINK_FIELDS = KEY + [
    "Instance",
    "LinkOrdinal",
    "Type",
    "Index",
    "Weight",
    "SurfacePointId",
    "Id",
]
EVENT_FIELDS = KEY + [
    "InAnalysisSpan",
    "EventId",
    "EventTimeRaw",
    "EventTimeUnit",
    "EventTimeSource",
    "EventTimeStatus",
    "EventTime_ns",
    "B_fm",
    "NTracks",
    "NPrimaries",
    "NPrimaryNeutrons",
    "NPrimaryProtons",
    "NHits",
    "NSurfacePoints",
    "NTOF400Points",
    "NTOF700Points",
    "NTrackingPoints",
]
DEFAULT_BRANCHES = {
    "surface": ["NdetSurfacePoint"],
    "tof400": ["TOF400Point", "Tof400Point"],
    "tof700": ["TOF700Point", "Tof700Point"],
    "tracking": ["SiliconPoint", "StsPoint", "GemPoint", "GEMPoint"],
}


def sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def need(obj, names):
    for name in names:
        getter = getattr(obj, name, None)
        if callable(getter):
            value = getter()
            if not math.isfinite(float(value)):
                raise ValueError(f"Nonfinite {name}")
            return value
    raise ValueError(f"{obj.ClassName()} lacks required getters {names}")


def ancestors(tracks):
    mothers = [int(need(track, ("GetMotherId",))) for track in tracks]
    roots = {}
    for start in range(len(tracks)):
        chain, seen, current = [], set(), start
        while current not in roots:
            if current in seen or not 0 <= current < len(tracks):
                raise ValueError(f"Invalid MC genealogy at track {start}")
            seen.add(current)
            chain.append(current)
            mother = mothers[current]
            if mother == -1:
                roots[current] = current
                break
            if mother < 0:
                raise ValueError(f"Unknown mother sentinel {mother} at {current}")
            current = mother
        for index in chain:
            roots[index] = roots[current]
    return mothers, roots


def event_clock(tree, config):
    """Keep the MC header clock in native units until its convention is documented."""
    spec = config.get("event_time")
    if spec is None:
        branches, getter, unit = ("MCEventHeader.", "MCEventHeader"), "GetT", "native"
    elif spec.get("mode") == "zero_transport_origin":
        branches, getter, unit = tuple(spec["branches"]), "GetT", "native"
        if not spec.get("evidence", "").strip():
            raise ValueError("Fixed transport origin needs a production reference")
    else:
        branches, getter, unit = (spec["branch"],), spec["getter"], spec["unit"]
        if unit not in ("ns", "us", "ms", "s") or not spec.get("evidence", "").strip():
            raise ValueError("Configured event_time needs a unit and a production reference")
    for branch in branches:
        header = tree_object(tree, (branch,))
        if not callable(getattr(header, getter, None)):
            continue
        raw = float(need(header, (getter,)))
        if spec and spec.get("mode") == "zero_transport_origin":
            if raw != 0:
                raise ValueError(f"Expected a zero MC transport origin, got {raw}")
            return dict(EventTimeRaw=raw, EventTimeUnit=unit,
                        EventTimeSource=f"{branch.rstrip('.')}.{getter}",
                        EventTimeStatus="zero_transport_origin", EventTime_ns=0.)
        ns = None
        if unit != "native":
            ns = raw * {"ns": 1., "us": 1.e3, "ms": 1.e6, "s": 1.e9}[unit]
            if not math.isfinite(ns):
                raise ValueError("Nonfinite event clock in ns")
        return dict(EventTimeRaw=raw, EventTimeUnit=unit,
                    EventTimeSource=f"{branch.rstrip('.')}.{getter}",
                    EventTimeStatus="header_clock" if ns is not None else "unit_unverified",
                    EventTime_ns=ns)
    if spec is not None:
        raise ValueError(f"Configured event_time {branches[0]}.{getter} unavailable")
    return dict(EventTimeRaw=None, EventTimeUnit=None, EventTimeSource=None,
                EventTimeStatus="unavailable", EventTime_ns=None)


def positive_cell(cell, identity, index, instance):
    try:
        signal = need(cell, ("GetSignal",))
        if signal <= 0:
            return None
        return dict(identity, Instance=instance, fX=need(cell, ("GetX",)),
                    fY=need(cell, ("GetY",)), fZ=need(cell, ("GetZ",)),
                    DetectorId=need(cell, ("GetArmId", "GetDetectorId")), LayerId=cell.GetLayerId(),
                    RowId=cell.GetRowId(), ColumnId=cell.GetColumnId(),
                    fTime=need(cell, ("GetTime",)), fELoss=signal)
    except ValueError as exc:
        raise ValueError(f"{identity['content']}, Row={identity['Row']}, cell={index}: {exc}") from exc


def checked_box_face(row, geometry):
    arm_id = row["ArmId"]
    plane = row["PlaneId"]
    if arm_id not in (1, 2) or plane not in range(1, 7):
        return -1, -1
    arm = geometry["arms"][str(int(arm_id))]
    offset = [row[f"{k}_cm"] - center for k, center in zip("XYZ", arm["center_cm"])]
    local = [sum(x * a for x, a in zip(offset, axis)) for axis in arm["axes"]]
    axis, side = divmod(int(plane) - 1, 2)
    sign = 2 * side - 1
    half = arm["half_sizes_cm"]
    eps = geometry["face_tolerance_cm"]
    if abs(local[axis] - sign * half[axis]) >= eps or any(abs(x) > h + eps for x, h in zip(local, half)):
        return -1, -1
    dot = sign * sum(row[f"P{k}_GeV"] * a for k, a in zip("xyz", arm["axes"][axis]))
    expected = 2 if dot < 0 else 1 if dot > 0 else 0
    direction = row["DirectionId"]
    return int(plane == 5), int(direction == 2) if direction in (1, 2) and direction == expected else -1


def point_row(point, identity, collection, index, entrance, geometry=None):
    row = dict(
        identity,
        collection=collection,
        PointId=index,
        Id=int(need(point, ("GetTrackID",))),
    )
    for field, getters in (
        ("DetectorId", ("GetDetectorID",)),
        ("StationId", ("GetStationId", "GetStationID")),
        ("ArmId", ("GetArmID", "GetArmId")),
        ("PlaneId", ("GetPlaneID", "GetPlaneId")),
        ("DirectionId", ("GetDirectionID", "GetDirectionId")),
        ("Length_cm", ("GetLength",)),
        ("ELoss_GeV", ("GetEnergyLoss",)),
    ):
        row[field] = member(point, getters)
    # Tracking points such as CbmStsPoint hide GetX/GetY behind extrapolators.
    # Use their stored entrance position so coordinates and momentum refer to the same point.
    for field, getters in (
        ("X_cm", ("GetXIn", "GetX")),
        ("Y_cm", ("GetYIn", "GetY")),
        ("Z_cm", ("GetZIn", "GetZ")),
        ("Px_GeV", ("GetPx",)),
        ("Py_GeV", ("GetPy",)),
        ("Pz_GeV", ("GetPz",)),
        ("Time_ns", ("GetTime",)),
    ):
        row[field] = float(need(point, getters))
    # Normals are outward and must come from the actual production geometry.
    # All crossings are exported; unresolved surface roles remain explicit.
    normal = (
        entrance.get((row["ArmId"], row["PlaneId"]))
        if collection == "surface"
        else None
    )
    row["EntranceSurface"] = 1 if normal is not None else -1
    row["Inward"] = (
        int(sum(row[k] * n for k, n in zip(("Px_GeV", "Py_GeV", "Pz_GeV"), normal)) < 0)
        if normal
        else -1
    )
    if collection == "surface" and geometry is not None:
        row["EntranceSurface"], row["Inward"] = checked_box_face(row, geometry)
    return row


def open_input(args):
    import ROOT

    ROOT.gROOT.SetBatch(True)
    for library in args.load_lib:
        if ROOT.gSystem.Load(library) < 0:
            raise ValueError(f"Cannot load {library}")
    if args.root_init:
        ROOT.gROOT.Macro(str(args.root_init.resolve()))
    source = ROOT.TFile.Open(str(args.input), "READ")
    if not source or source.IsZombie():
        raise ValueError("Cannot open ROOT input")
    tree_names = set()
    for key in source.GetListOfKeys():
        klass = ROOT.TClass.GetClass(key.GetClassName())
        if klass and klass.InheritsFrom("TTree"):
            tree_names.add(key.GetName())
    tree_names = sorted(tree_names)
    selected = args.tree
    if selected == "auto":
        selected = next(
            (name for name in ("bmndata", "cbmsim") if name in tree_names),
            tree_names[0] if len(tree_names) == 1 else None,
        )
    tree = source.Get(selected) if selected is not None else None
    if not tree or not tree.InheritsFrom("TTree"):
        source.Close()
        available = ", ".join(tree_names) or "(none)"
        if args.tree == "auto":
            reason = (
                "Ambiguous automatic tree selection" if len(tree_names) > 1
                else "No TTree found for automatic selection"
            )
        else:
            reason = f"Requested object {args.tree!r} is missing or is not a TTree"
        raise ValueError(f"{reason}; available TTrees: {available}")
    return ROOT, source, tree


def surface_link_types(root, source, config):
    schema = config.get("surface_link_schema")
    if schema is None:
        enum = getattr(getattr(root, "BmnNdetCell", None), "LinkType", None)
        threshold = getattr(enum, "SurfaceMCPointCrossThr", None)
        if threshold is None:
            raise ValueError("SurfaceMCPointCrossThr unavailable in runtime dictionary; a verified stored link schema is required")
        return {int(threshold): "SurfaceMCPointCrossThr"}

    version = schema["cell_class_version"]
    checksum = schema["cell_streamer_checksum"]
    streamers = {(int(info.GetClassVersion()), int(info.GetCheckSum()))
                 for info in source.GetStreamerInfoList() if info.GetName() == "BmnNdetCell"}
    if streamers != {(version, checksum)}:
        raise ValueError(f"DST BmnNdetCell streamer differs from the configured link schema: {sorted(streamers)}")
    types = {int(code): name for code, name in schema["types"].items()}
    if (len(types) != len(schema["types"]) or min(types, default=-1) < 0
            or list(types.values()).count("SurfaceMCPointCrossThr") != 1
            or set(types.values()) - {"SurfaceMCPoint", "SurfaceMCPointCrossThr"}
            or len(types) != len(set(types.values()))
            or not schema.get("source_commit")):
        raise ValueError("Invalid stored surface link schema")
    return types


def checked_surface_dictionary(root, source):
    name = "BmnNdetSurfacePoint"
    dictionary = root.TClass.GetClass(name)
    if not dictionary or not dictionary.IsLoaded():
        raise ValueError(f"{name} dictionary is unavailable; load the HGND build that contains it")
    stored = {(int(info.GetClassVersion()), int(info.GetCheckSum()))
              for info in source.GetStreamerInfoList() if info.GetName() == name}
    loaded = (int(dictionary.GetClassVersion()), int(dictionary.GetCheckSum()))
    if stored != {loaded}:
        raise ValueError(f"{name} streamer mismatch: stored {sorted(stored)}, loaded {loaded}")
    return {"class": name, "version": loaded[0], "checksum": loaded[1]}


def schema_presence(tree, choices):
    candidates = dict(choices)
    candidates.update(
        mc_track_sources=[
            "MCTrack", "BmnMCInfo.fMCTracks", "BmnMCInfo.", "BmnMCInfo"
        ],
        hgnd_event=["NdetEvent", "NdetEvent."],
        hgnd_cells=["NdetCell", "NdetCell.", "NdetEvent.fCells"],
    )
    return {
        family: {
            "status": (
                "present" if any(tree.GetBranch(name) for name in names) else "absent"
            ),
            "branches": {name: bool(tree.GetBranch(name)) for name in names},
        }
        for family, names in candidates.items()
    }


def export(args):
    root, source, tree = open_input(args)
    inventory = [
        {"name": b.GetName(), "class": b.GetClassName()}
        for b in tree.GetListOfBranches()
    ]
    config = json.loads(args.config.read_bytes()) if args.config else {}
    choices = config.get("branches", DEFAULT_BRANCHES)
    if set(choices) != set(DEFAULT_BRANCHES):
        raise ValueError("Branch map must specify surface, tof400, tof700, tracking")
    available = {
        key: [name for name in names if tree.GetBranch(name)]
        for key, names in choices.items()
    }
    if any(len(available[key]) > 1 for key in ("surface", "tof400", "tof700")):
        raise ValueError(
            "Choose one collection per detector wall/surface in the branch map"
        )
    n_entries = int(tree.GetEntries())
    info = {
        "schema": "bmn-response-export-v1",
        "state": "inspected",
        "content": args.content,
        "input": str(args.input.resolve()),
        "entries_in_file": n_entries,
        "branches": inventory,
        "tree": tree.GetName(),
        "load_libraries": args.load_lib,
        "root_init": str(args.root_init.resolve()) if args.root_init else None,
        "root_init_sha256": sha(args.root_init) if args.root_init else None,
        "selected_collections": available,
        "root_version": root.gROOT.GetVersion(),
        "vmcworkdir": os.environ.get("VMCWORKDIR"),
        "config": config,
        "bmnroot_config": os.environ.get("BMNROOT_CONFIG"),
        "bmnroot_build_id": os.environ.get("BMNROOT_BUILD_ID"),
        "source_sha256": sha(Path(__file__)),
        "root_io_sha256": sha(
            Path(__file__).resolve().parents[1] / "proton_pid/root_io.py"
        ),
    }
    if args.inspect:
        info["schema_presence"] = schema_presence(tree, choices)
        info["inspection_status"] = (
            "Schema inventory only. Branch presence does not establish populated "
            "collections, digitized HGND hit coverage, or physics response. "
            "MC track sources include BmnMCInfo containers; binding is reported "
            "separately. HGND cells may be stored inside NdetEvent without a "
            "separate cell branch."
        )
        if n_entries and tree.GetEntry(0) <= 0:
            raise ValueError("Cannot read first event")
        info["mc_tracks_available"] = mc_array(tree) is not None if n_entries else None
        info["first_event_clock"] = event_clock(tree, config) if n_entries else None
        serialized = json.dumps(info, indent=2, allow_nan=False) + "\n"
        if args.inventory_output:
            with args.inventory_output.open("x") as stream:
                stream.write(serialized)
        else:
            print(serialized)
        source.Close()
        return
    if args.output is None or not args.content:
        raise ValueError("Export requires --output and stable --content")
    if any(tree.GetBranch(name) for name in ("NdetEvent", "NdetEvent.")):
        surface_types = surface_link_types(root, source, config)
        info["resolved_surface_link_types"] = surface_types
    else:
        surface_types = {}
    if config.get("surface_link_schema") is not None:
        if not available["surface"] or not surface_types:
            raise ValueError("A DST surface link schema requires NdetEvent and its surface-point collection")
    if config.get("require_surface_point_dictionary") or config.get("surface_link_schema") is not None:
        if not available["surface"]:
            raise ValueError("Required HGND surface-point collection is missing")
        info["surface_point_dictionary"] = checked_surface_dictionary(root, source)
    n_events = min(n_entries, args.max_events) if args.max_events > 0 else n_entries
    analysis_span = (
        args.processed_span if args.processed_span is not None else n_entries
    )
    if analysis_span > n_entries:
        raise ValueError("Registered processed span exceeds ROOT entries")
    counter_ids = {
        field: getattr(root, enum_name, None)
        for field, enum_name in POINT_COUNTER_ENUMS.items()
    }
    info["mc_point_counter_enums"] = {
        field: {
            "name": POINT_COUNTER_ENUMS[field],
            "value": int(value) if value is not None else None,
        }
        for field, value in counter_ids.items()
    }
    info["mc_point_counter_status"] = (
        "Raw stored GetNPoints counters. Filling and agreement with point collections "
        "must be established on the production before use as a reach selection."
    )
    geometry = config.get("surface_geometry")
    if geometry is not None:
        if (set(geometry["arms"]) != {"1", "2"} or geometry["face_tolerance_cm"] <= 0
                or not geometry.get("geometry_sha256")):
            raise ValueError("Invalid HGND box geometry")
    entrance = {}
    for item in config.get("entrance_surfaces", []):
        normal = tuple(float(v) for v in item["outward_normal"])
        if (
            len(normal) != 3
            or not all(math.isfinite(v) for v in normal)
            or sum(v * v for v in normal) <= 0
        ):
            raise ValueError("Invalid outward normal")
        key = (int(item["arm"]), int(item["plane"]))
        if key in entrance:
            raise ValueError("Duplicate entrance surface")
        entrance[key] = normal
    args.output.mkdir(parents=True, exist_ok=False)
    before = args.input.stat()
    input_sha = sha(args.input)
    specs = {
        "events": EVENT_FIELDS,
        "tracks": TRACK_FIELDS,
        "points": POINT_FIELDS,
        "hits": HIT_FIELDS,
        "links": LINK_FIELDS,
    }
    totals = {key: 0 for key in specs}
    clock_status = {}
    entrance_points = inward_points = unresolved_surface_rows = 0
    fixed_transport_origin = (config.get("event_time") or {}).get("mode") == "zero_transport_origin"
    with ExitStack() as stack:
        writers = {}
        for key, fields in specs.items():
            handle = stack.enter_context(
                gzip.open(args.output / (key + ".csv.gz.part"), "xt", newline="")
            )
            writers[key] = csv.DictWriter(handle, fieldnames=fields)
            writers[key].writeheader()
        for row_index in range(n_events):
            if tree.GetEntry(row_index) <= 0:
                raise ValueError(f"Cannot read event {row_index}")
            identity = {"content": args.content, "Row": row_index}
            array = mc_array(tree)
            if array is None:
                raise ValueError("MC track collection absent")
            tracks = [array.At(i) for i in range(array.GetEntriesFast())]
            if any(not track for track in tracks):
                raise ValueError("Hole in MC track array")
            mothers, roots = ancestors(tracks)
            primary_n = primary_p = n_primary = 0
            for index, track in enumerate(tracks):
                pdg = int(need(track, ("GetPdgCode",)))
                primary = mothers[index] == -1
                n_primary += primary
                primary_n += primary and pdg == 2112
                primary_p += primary and pdg == 2212
                mass = float(need(track, ("GetMass",)))
                energy = float(need(track, ("GetEnergy",)))
                values = dict(
                    identity,
                    Id=index,
                    MotherId=mothers[index],
                    PrimaryAncestorId=roots[index],
                    PDG=pdg,
                    E=energy,
                    Ekin=energy - mass,
                    Mass=mass,
                )
                for field, getter in (
                    ("Px", "GetPx"),
                    ("Py", "GetPy"),
                    ("Pz", "GetPz"),
                    ("vX", "GetStartX"),
                    ("vY", "GetStartY"),
                    ("vZ", "GetStartZ"),
                ):
                    values[field] = float(need(track, (getter,)))
                values["StartTime_ns"] = member(track, ("GetStartT",))
                if primary and fixed_transport_origin and float(values["StartTime_ns"]) != 0:
                    raise ValueError(f"{args.content}, Row={row_index}, track={index}: nonzero primary start time")
                get_n_points = getattr(track, "GetNPoints", None)
                for field, detector in counter_ids.items():
                    value = (
                        int(get_n_points(detector))
                        if callable(get_n_points) and detector is not None
                        else -1
                    )
                    if value < -1:
                        raise ValueError(f"Invalid stored point counter {field}")
                    values[field] = value
                writers["tracks"].writerow(values)
                totals["tracks"] += 1
            point_counts = {key: 0 if names else -1 for key, names in available.items()}
            surfaces = None
            for family, names in available.items():
                for name in names:
                    points = tree_object(tree, (name,))
                    if points is None:
                        raise ValueError(f"Cannot bind present point branch {name}")
                    if family == "surface":
                        surfaces = points
                    for index in range(points.GetEntriesFast()):
                        try:
                            point = point_row(points.At(index), identity, family, index, entrance, geometry)
                        except (AttributeError, TypeError, ValueError) as exc:
                            raise ValueError(f"{args.content}, Row={row_index}, {name}[{index}]: {exc}") from exc
                        point["collection"] = family + ":" + name
                        entrance_points += point["EntranceSurface"] == 1
                        inward_points += point["EntranceSurface"] == 1 and point["Inward"] == 1
                        unresolved_surface_rows += geometry is not None and family == "surface" and point["Inward"] < 0
                        if not 0 <= point["Id"] < len(tracks):
                            raise ValueError(f"Invalid point MC track: {name}/{index}")
                        writers["points"].writerow(point)
                        totals["points"] += 1
                        point_counts[family] += 1
            event = tree_object(tree, ("NdetEvent", "NdetEvent."))
            n_hits = 0 if event is not None else -1
            if event is not None:
                for index in range(event.GetTotalCells()):
                    cell = event.GetCells().At(index)
                    try:
                        hit = positive_cell(cell, identity, index, n_hits + 1)
                    except ValueError as exc:
                        failure = dict(identity, state="invalid_cell", cell_index=index,
                                       input=str(args.input), reason=str(exc))
                        (args.output / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
                        raise
                    if hit is None:
                        continue
                    n_hits += 1
                    writers["hits"].writerow(hit)
                    totals["hits"] += 1
                    for ordinal in range(cell.GetNLinks()):
                        link = cell.GetLink(ordinal)
                        kind = int(link.GetType())
                        target = int(link.GetIndex())
                        pid = -1
                        if kind in surface_types:
                            if (
                                surfaces is None
                                or not 0 <= target < surfaces.GetEntriesFast()
                            ):
                                raise ValueError(f"{args.content}, Row={row_index}, cell={index}: "
                                                 f"unresolved HGND surface link type {kind}, index {target}")
                            pid = int(surfaces.At(target).GetTrackID())
                        writers["links"].writerow(
                            dict(
                                identity,
                                Instance=n_hits,
                                LinkOrdinal=ordinal,
                                Type=kind,
                                Index=target,
                                Weight=link.GetWeight(),
                                SurfacePointId=target if kind in surface_types else -1,
                                Id=pid,
                            )
                        )
                        totals["links"] += 1
            header = tree_object(
                tree,
                (
                    "DstEventHeader.",
                    "DstEventHeader",
                    "MCEventHeader.",
                    "MCEventHeader",
                ),
            )
            clock = event_clock(tree, config)
            status = clock["EventTimeStatus"]
            clock_status[status] = clock_status.get(status, 0) + 1
            writers["events"].writerow(
                dict(
                    identity,
                    **clock,
                    InAnalysisSpan=int(row_index < analysis_span),
                    EventId=int(member(header, ("GetEventId", "GetEventID"), -1)),
                    B_fm=member(header, ("GetB",)),
                    NTracks=len(tracks),
                    NPrimaries=n_primary,
                    NPrimaryNeutrons=primary_n,
                    NPrimaryProtons=primary_p,
                    NHits=n_hits,
                    NSurfacePoints=point_counts["surface"],
                    NTOF400Points=point_counts["tof400"],
                    NTOF700Points=point_counts["tof700"],
                    NTrackingPoints=point_counts["tracking"],
                )
            )
            totals["events"] += 1
    source.Close()
    after = args.input.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Input changed during conversion")
    outputs = {}
    for key in specs:
        final = args.output / (key + ".csv.gz")
        (args.output / (key + ".csv.gz.part")).rename(final)
        outputs[final.name] = {"bytes": final.stat().st_size, "sha256": sha(final)}
    info.update(
        state="complete",
        entries_processed=n_events,
        registered_processed_span=analysis_span,
        analysis_events_processed=min(n_events, analysis_span),
        input_sha256=input_sha,
        input_bytes=after.st_size,
        input_mtime_ns=after.st_mtime_ns,
        counts=totals,
        files=outputs,
        units={
            "positions": "cm",
            "momenta": "GeV/c",
            "energies": "GeV",
            "point_time": "ns; verify production class",
            "start_time": "ns (CbmMCTrack::GetStartT)" if geometry is not None
                          else "native GetStartT units; verify production",
            **({"hgnd_surface_time": "ns, VMC event clock", "hgnd_cell_time": "ns, digit threshold clock"}
               if geometry is not None else {}),
        },
        event_clock_counts=clock_status,
        entrance_map_configured=bool(entrance) or geometry is not None,
        mapped_surface_points=entrance_points,
        inward_mapped_surface_points=inward_points,
        unresolved_surface_geometry_rows=unresolved_surface_rows if geometry is not None else None,
        entrance_definition_resolved=geometry is not None and unresolved_surface_rows == 0,
        entrance_validation=("Each surface row was checked against the pinned HGND arm envelope. "
                             "First entry and prompt-response selection remain downstream."
                             if geometry is not None else "First front entry and orientation require a production pilot."),
        bmn_reach_status="transport-point MC proxy; no tracking/PID efficiency applied",
        event_key="(content, Row); Row is the zero-based TTree entry, including zero-hit events",
    )
    (args.output / "manifest.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "state": "complete",
                "entries": n_events,
                "output": str(args.output),
                "counts": totals,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--tree", default="bmndata",
        help="Exact TTree name, or auto: prefer bmndata, then cbmsim, then a sole TTree",
    )
    parser.add_argument("--content", default="")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--root-init", type=Path)
    parser.add_argument("--load-lib", action="append", default=[])
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument(
        "--processed-span",
        type=int,
        help="Registered legacy analysis span; all exported events are retained",
    )
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument(
        "--inventory-output",
        type=Path,
        help="Write inspection JSON separately from ROOT messages",
    )
    arguments = parser.parse_args()
    if arguments.max_events < 0:
        parser.error("--max-events must be nonnegative")
    if arguments.processed_span is not None and arguments.processed_span < 0:
        parser.error("--processed-span must be nonnegative")
    export(arguments)
