from types import SimpleNamespace
import csv
import gzip
import json

import pytest

from scripts.export_bmn_response import event_clock, positive_cell
from scripts import export_bmn_response as exporter
from scripts.verify_bmn_response_export import verify


def tree_with_clock(value):
    return SimpleNamespace(
        GetBranch=lambda name: name == "MCEventHeader",
        MCEventHeader=SimpleNamespace(GetT=lambda: value),
    )


def test_native_clock_preserves_zero_without_assuming_nanoseconds():
    row = event_clock(tree_with_clock(0), {})
    assert row["EventTimeRaw"] == 0
    assert row["EventTime_ns"] is None
    assert row["EventTimeStatus"] == "unit_unverified"


def test_clock_with_documented_units_and_missing_source():
    config = {"event_time": {"branch": "MCEventHeader", "getter": "GetT",
                             "unit": "us", "evidence": "test clock definition"}}
    row = event_clock(tree_with_clock(0.125), config)
    assert (row["EventTimeRaw"], row["EventTime_ns"]) == (0.125, 125)
    assert row["EventTimeSource"] == "MCEventHeader.GetT"
    absent = SimpleNamespace(GetBranch=lambda _: False)
    assert event_clock(absent, {})["EventTimeStatus"] == "unavailable"
    with pytest.raises(ValueError, match="unavailable"):
        event_clock(absent, config)
    with pytest.raises(ValueError, match="Nonfinite"):
        event_clock(tree_with_clock(float("nan")), config)


def test_zero_transport_origin_keeps_header_units_unassigned():
    config = {"event_time": {"mode": "zero_transport_origin",
                             "branches": ["MCEventHeader.", "MCEventHeader"],
                             "evidence": "simulated event clock"}}
    result = event_clock(tree_with_clock(0), config)
    assert result["EventTime_ns"] == 0
    assert result["EventTimeUnit"] == "native"
    with pytest.raises(ValueError, match="zero MC transport origin"):
        event_clock(tree_with_clock(1), config)


def test_hgnd_box_face_and_direction_keep_mismatches_unresolved():
    geometry = {
        "face_tolerance_cm": 0.001,
        "arms": {"1": {"center_cm": [0, 0, 730], "half_sizes_cm": [22, 22, 24.8],
                       "axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}},
    }
    row = {"ArmId": 1, "PlaneId": 5, "DirectionId": 2,
           "X_cm": 0, "Y_cm": 0, "Z_cm": 705.2, "Px_GeV": 0, "Py_GeV": 0, "Pz_GeV": 1}
    assert exporter.checked_box_face(row, geometry) == (1, 1)
    assert exporter.checked_box_face({**row, "DirectionId": 1}, geometry) == (1, -1)
    assert exporter.checked_box_face({**row, "Z_cm": 730}, geometry) == (-1, -1)
    rear = {**row, "PlaneId": 6, "Z_cm": 754.8, "Pz_GeV": -1}
    assert exporter.checked_box_face(rear, geometry) == (0, 1)


def cell(signal, time=5.0, x=1.0):
    return SimpleNamespace(GetSignal=lambda: signal, GetTime=lambda: time,
                           GetX=lambda: x, GetY=lambda: 2., GetZ=lambda: 3.,
                           GetArmId=lambda: 0, GetLayerId=lambda: 2,
                           GetRowId=lambda: 4, GetColumnId=lambda: 6)


@pytest.mark.parametrize("signal,time,x", [(float("nan"), 1, 0), (float("inf"), 1, 0),
                                          (1, float("nan"), 0), (1, 1, float("-inf"))])
def test_invalid_hit_identifies_event_and_cell(signal, time, x):
    with pytest.raises(ValueError, match="sample, Row=4, cell=19: Nonfinite"):
        positive_cell(cell(signal, time, x), {"content": "sample", "Row": 4}, 19, 1)


def test_positive_and_inactive_cells():
    key = {"content": "sample", "Row": 4}
    assert positive_cell(cell(0), key, 19, 1) is None
    assert positive_cell(cell(-1), key, 19, 1) is None
    assert positive_cell(cell(0.2), key, 19, 1) == dict(
        key, Instance=1, fX=1., fY=2., fZ=3., DetectorId=0,
        LayerId=2, RowId=4, ColumnId=6, fTime=5., fELoss=0.2)
    renamed = cell(0.2)
    del renamed.GetArmId
    renamed.GetDetectorId = lambda: 1
    assert positive_cell(renamed, key, 19, 1)["DetectorId"] == 1


def test_sts_point_keeps_stored_entrance_position():
    point = SimpleNamespace(
        GetTrackID=lambda: 4, GetX=lambda z: 90. + z, GetY=lambda z: 80. + z,
        GetXIn=lambda: 1.25, GetYIn=lambda: -2.5, GetZIn=lambda: 9., GetZ=lambda: 99.,
        GetPx=lambda: .1, GetPy=lambda: .2, GetPz=lambda: .3, GetTime=lambda: 5.,
    )
    row = exporter.point_row(point, {"content": "run", "Row": 3}, "tracking", 7, {})
    assert tuple(row[name] for name in ("X_cm", "Y_cm", "Z_cm")) == (1.25, -2.5, 9.)
    assert tuple(row[name] for name in ("Px_GeV", "Py_GeV", "Pz_GeV")) == (.1, .2, .3)


@pytest.mark.parametrize(("loaded", "checksum"), [(True, 123), (False, 123), (True, 124)])
def test_surface_point_requires_exact_loaded_dictionary(loaded, checksum):
    stored = SimpleNamespace(GetName=lambda: "BmnNdetSurfacePoint", GetClassVersion=lambda: 3,
                             GetCheckSum=lambda: 123)
    source = SimpleNamespace(GetStreamerInfoList=lambda: [stored])
    dictionary = SimpleNamespace(IsLoaded=lambda: loaded, GetClassVersion=lambda: 3,
                                 GetCheckSum=lambda: checksum)
    root = SimpleNamespace(TClass=SimpleNamespace(GetClass=lambda _: dictionary))
    if not loaded:
        with pytest.raises(ValueError, match="dictionary is unavailable"):
            exporter.checked_surface_dictionary(root, source)
    elif checksum != 123:
        with pytest.raises(ValueError, match="streamer mismatch"):
            exporter.checked_surface_dictionary(root, source)
    else:
        assert exporter.checked_surface_dictionary(root, source) == {
            "class": "BmnNdetSurfacePoint", "version": 3, "checksum": 123,
        }


@pytest.mark.parametrize(("signal", "stored_checksum"),
                         [(0.2, None), (float("nan"), None), (0.2, 1909683200), (0.2, 2)],
                         ids=["valid", "nonfinite", "stored-schema", "invalid-streamer"])
def test_complete_export_requires_valid_cells(monkeypatch, tmp_path, signal, stored_checksum):
    source = tmp_path / "input.root"
    source.write_bytes(b"fixture")
    destination = tmp_path / "converted"
    args = SimpleNamespace(input=source, output=destination, config=None, content="run",
                           load_lib=[], root_init=None, inspect=False, processed_span=None,
                           max_events=0)
    sample = cell(signal)
    sample.GetNLinks = lambda: 1
    sample.GetLink = lambda _: SimpleNamespace(GetType=lambda: 1, GetIndex=lambda: 0,
                                                GetWeight=lambda: 1.)
    streamers = []
    if stored_checksum is not None:
        args.config = tmp_path / "branch_map.json"
        args.config.write_text(json.dumps({"surface_link_schema": {
            "cell_class_version": 5, "cell_streamer_checksum": 1909683200,
            "types": {"5": "SurfaceMCPoint", "6": "SurfaceMCPointCrossThr"},
            "source_commit": "fixture",
        }}))
        streamers = [SimpleNamespace(GetName=lambda: "BmnNdetCell", GetClassVersion=lambda: 5,
                                     GetCheckSum=lambda: stored_checksum)]
        streamers.append(SimpleNamespace(GetName=lambda: "BmnNdetSurfacePoint", GetClassVersion=lambda: 3,
                                         GetCheckSum=lambda: 123))
        sample.GetNLinks = lambda: 2
        sample.GetLink = lambda ordinal: SimpleNamespace(GetType=lambda: 5 + ordinal, GetIndex=lambda: 0,
                                                        GetWeight=lambda: 1.)
    getters = {"GetMotherId": -1, "GetPdgCode": 2112, "GetEnergy": 1.5, "GetMass": .939,
               "GetPx": 0., "GetPy": 0., "GetPz": 1., "GetStartX": 0., "GetStartY": 0., "GetStartZ": 0.}
    track = SimpleNamespace(**{key: (lambda v=value: v) for key, value in getters.items()})
    point = SimpleNamespace(GetTrackID=lambda: 0, GetX=lambda: 0., GetY=lambda: 0.,
                            GetZ=lambda: 100., GetPx=lambda: 0., GetPy=lambda: 0.,
                            GetPz=lambda: 1., GetTime=lambda: 5., GetDirectionID=lambda: 2)
    tree = SimpleNamespace(
        GetListOfBranches=lambda: [], GetName=lambda: "cbmsim", GetEntries=lambda: 1,
        GetBranch=lambda name: name in {"MCEventHeader", "NdetEvent", "MCTrack", "NdetSurfacePoint"},
        GetEntry=lambda row: 1, MCTrack=SimpleNamespace(GetEntriesFast=lambda: 1, At=lambda _: track),
        NdetSurfacePoint=SimpleNamespace(GetEntriesFast=lambda: 1, At=lambda _: point),
        MCEventHeader=SimpleNamespace(GetT=lambda: 0),
        NdetEvent=SimpleNamespace(GetTotalCells=lambda: 1,
                                  GetCells=lambda: SimpleNamespace(At=lambda idx: sample)))
    root = SimpleNamespace(gROOT=SimpleNamespace(GetVersion=lambda: "fixture"),
                           BmnNdetCell=SimpleNamespace(LinkType=SimpleNamespace(SurfaceMCPointCrossThr=1)))
    root.TClass = SimpleNamespace(GetClass=lambda _: SimpleNamespace(IsLoaded=lambda: True,
                                                                     GetClassVersion=lambda: 3,
                                                                     GetCheckSum=lambda: 123))
    file = SimpleNamespace(Close=lambda: None, GetStreamerInfoList=lambda: streamers)
    monkeypatch.setattr(exporter, "open_input", lambda _: (root, file, tree))
    if stored_checksum == 2:
        with pytest.raises(ValueError, match="streamer differs"):
            exporter.export(args)
        assert not destination.exists()
        return
    if signal != signal:
        with pytest.raises(ValueError, match="run, Row=0, cell=0: Nonfinite GetSignal"):
            exporter.export(args)
        failure = json.loads((destination / "failure.json").read_bytes())
        assert (failure["content"], failure["Row"], failure["cell_index"]) == ("run", 0, 0)
        assert failure["state"] == "invalid_cell"
        assert not (destination / "manifest.json").exists()
        assert not (destination / "hits.csv.gz").exists()
        return
    exporter.export(args)
    manifest = json.loads((destination / "manifest.json").read_bytes())
    assert manifest["counts"]["hits"] == 1
    assert manifest["event_clock_counts"] == {"unit_unverified": 1}
    assert not manifest["entrance_definition_resolved"]
    with gzip.open(destination / "events.csv.gz", "rt") as stream:
        row, = csv.DictReader(stream)
    assert row["EventTimeRaw"] == "0.0" and row["EventTime_ns"] == ""
    with gzip.open(destination / "points.csv.gz", "rt") as stream:
        crossing, = csv.DictReader(stream)
    assert crossing["DirectionId"] == "2"
    assert crossing["Inward"] == "-1"

    receipt = verify(destination)
    assert receipt["export_integrity"] == "passed"
    assert receipt["first_entry"] == "pending_production_check"
    assert receipt["prompt_timing"] == "pending_production_check"
    assert receipt["generator_independence"] == "pending_provenance_check"
    if stored_checksum is not None:
        assert manifest["resolved_surface_link_types"] == {"5": "SurfaceMCPoint", "6": "SurfaceMCPointCrossThr"}
        assert manifest["surface_point_dictionary"]["checksum"] == 123
        with gzip.open(destination / "links.csv.gz", "rt") as stream:
            assert [(r["Type"], r["SurfacePointId"], r["Id"]) for r in csv.DictReader(stream)] == [
                ("5", "0", "0"), ("6", "0", "0"),
            ]
        return

    link_path = destination / "links.csv.gz"
    original = link_path.read_bytes()
    with gzip.open(link_path, "rt") as stream:
        link, = csv.DictReader(stream)
    link["Id"] = "9"
    with gzip.open(link_path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, exporter.LINK_FIELDS)
        writer.writeheader()
        writer.writerow(link)
    manifest_path = destination / "manifest.json"
    original_manifest = manifest_path.read_bytes()
    manifest["files"][link_path.name] = {"bytes": link_path.stat().st_size,
                                         "sha256": exporter.sha(link_path)}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="links: unresolved surface target"):
        verify(destination)
    link_path.write_bytes(original)
    manifest_path.write_bytes(original_manifest)
    manifest = json.loads(original_manifest)

    row["NHits"] = "0"
    event_path = destination / "events.csv.gz"
    with gzip.open(event_path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, exporter.EVENT_FIELDS)
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="events: file identity differs"):
        verify(destination)
    # Even consistent file checksums cannot hide a mismatch between tables.
    manifest["files"][event_path.name] = {"bytes": event_path.stat().st_size,
                                         "sha256": exporter.sha(event_path)}
    (destination / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Row 0: hit count differs"):
        verify(destination)
