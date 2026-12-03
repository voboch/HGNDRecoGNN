#!/usr/bin/env python3
"""Inventory existing SMASH simulation pairs and export one named pair per run."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import groupby, zip_longest
import json
from pathlib import Path
import subprocess
import sys

from compare_bmn_pilot_pairs import POINT_IDENTITY, TRACK_IDENTITY, rows, wall_protons
from discover_bmn_response_inputs import SETTINGS, inventory, write_new_json
from export_bmn_response import sha
from export_bmn_tof_pilot import read_part
from verify_bmn_response_export import TABLES


SCRIPTS = Path(__file__).resolve().parent
REPORTS = SCRIPTS.parent / "reports" / "response_export_20261118"
MAPS = {
    "transport": REPORTS / "branch_map_transport_pilot_20261202.json",
    "dst": REPORTS / "branch_map_dst_pilot_20261202.json",
}
FULL_MAPS = {
    "transport": REPORTS / "branch_map_transport_full_20261203.json",
    "dst": REPORTS / "branch_map_dst_full_20261203.json",
}
PREFIX = {"transport": "bmnsim_", "dst": "bmndst_"}


def signature(path):
    info = path.stat()
    return {"input": str(path.resolve()), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
            "device": info.st_dev, "inode": info.st_ino}


def input_id(record):
    if record["inode"] > 0:
        return record["device"], record["inode"]
    return record["input"]


def make_plan(base):
    candidates = defaultdict(list)
    skipped = []
    prior = json.loads((REPORTS / "input_bmnsim_pilot_available_20261203.json").read_bytes())
    prior_keys = {item["content"] for item in prior}
    for setting in SETTINGS:
        batches = ("0_1000", "500_1000") if setting == "Spot90MeV" else ("0_1000",)
        for batch in batches:
            path = base / f"Smash_XeCs_2870MeV_{setting}_NoAbsorber" / batch
            scanned = inventory(path, setting, "*.mcini.root")
            if scanned["status"] != "ok":
                skipped.append({"directory": str(path), "reason": scanned["status"]})
            roles = defaultdict(dict)
            for record in scanned["root_files"]:
                name = record["name"]
                for role, prefix in PREFIX.items():
                    if name.startswith(prefix) and name.endswith(".mcini.root"):
                        roles[name[len(prefix):]][role] = record
            for suffix, records in roles.items():
                content = f"ncx_{batch}/spot{setting[4:-3]}/bmnsim_{suffix}"
                try:
                    pair = {}
                    for role in PREFIX:
                        record = records.get(role)
                        if record is None or record["status"] != "readable_nonempty":
                            status = record["status"] if record else "missing"
                            raise ValueError(f"{role}: {status}")
                        pair[role] = signature(path / record["name"])
                except (OSError, ValueError) as exc:
                    skipped.append({"content": content, "reason": str(exc)})
                    continue
                candidates[setting, suffix].append({"content": content, **pair})

    pairs = []
    for options in candidates.values():
        identities = {tuple(input_id(p[role]) for role in PREFIX) for p in options}
        if len(identities) == 1:
            pairs.append(options[0])
        else:
            skipped.append({"contents": [p["content"] for p in options],
                            "reason": "same production suffix has multiple candidate pairs"})
    aliases = Counter((role, input_id(p[role])) for p in pairs for role in PREFIX)
    unique = []
    for pair in sorted(pairs, key=lambda p: p["content"]):
        if any(aliases[role, input_id(pair[role])] != 1 for role in PREFIX):
            skipped.append({"content": pair["content"], "reason": "source resolves to another pair's input"})
        else:
            unique.append({"number": len(unique) + 1,
                           "content_previously_in_100_row_pilot": pair["content"] in prior_keys,
                           **pair})
    return {"simulation_dir": str(base), "pairs": unique, "skipped": skipped,
            "branch_map_sha256": {role: sha(path) for role, path in MAPS.items()}}


def checked_manifest(folder, identity, content, config, max_events):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    total = manifest["entries_in_file"]
    expected = min(total, max_events) if max_events else total
    fields = ("input", "input_bytes", "input_mtime_ns")
    if (manifest["state"] != "complete" or manifest["content"] != content
            or tuple(manifest[k] for k in fields) != tuple(identity[k] for k in ("input", "bytes", "mtime_ns"))
            or expected <= 0 or manifest["entries_processed"] != expected
            or manifest["config"] != json.loads(config.read_bytes())
            or set(manifest["files"]) != {f"{name}.csv.gz" for name in TABLES}):
        raise ValueError(f"{folder}: saved export differs from the planned input or row range")
    for name, pin in manifest["files"].items():
        path = folder / name
        if path.stat().st_size != pin["bytes"] or sha(path) != pin["sha256"]:
            raise ValueError(f"{path}: saved export bytes differ from the manifest")
    return manifest


def compare_exports(dst, transport, count, hits, check_direction=False):
    """Check event alignment in order and resolve TOF references one event at a time."""
    totals = Counter()
    with ExitStack() as stack:
        sources = {(role, table): stack.enter_context(rows(folder, table))
                   for role, folder in (("dst", dst), ("transport", transport))
                   for table in ("events", "tracks", "points")}
        groups = {key: iter(groupby(stream, key=lambda r: int(r["Row"])))
                  for key, stream in sources.items() if key[1] != "events"}
        pending = {key: next(stream, (count, ())) for key, stream in groups.items()}
        events = zip_longest(sources["dst", "events"], sources["transport", "events"])
        for row, event_pair in enumerate(events):
            a, b = event_pair
            if a is None or b is None or int(a["Row"]) != row or int(b["Row"]) != row or row >= count:
                raise ValueError(f"Row {row}: incomplete or unordered event export")
            if a["NTracks"] != b["NTracks"] or a["content"] != b["content"]:
                raise ValueError(f"Row {row}: DST and transport event inventories differ")
            totals["events"] += 1
            group = {}
            for key, (next_row, records) in pending.items():
                if next_row < row:
                    raise ValueError(f"Row {next_row}: invalid order in {key}")
                group[key] = list(records) if next_row == row else []
                if next_row == row:
                    pending[key] = next(groups[key], (count, ()))
            left, right = group["dst", "tracks"], group["transport", "tracks"]
            if len(left) != int(a["NTracks"]) or len(left) != len(right):
                raise ValueError(f"Row {row}: track count differs from the event ledger")
            protons = set()
            for a, b in zip(left, right):
                if any(a[k] != b[k] for k in TRACK_IDENTITY):
                    raise ValueError(f"Row {row}: DST and transport MC tracks differ")
                if a["PDG"] == "2212" and a["MotherId"] == "-1":
                    protons.add(int(a["Id"]))
                totals["exact_tracks"] += 1
            point_fields = ("PointId", *POINT_IDENTITY, "EntranceSurface", "Inward")
            if check_direction:
                point_fields += ("DirectionId",)
            surface = {
                role: [tuple(p[k] for k in point_fields) for p in group[role, "points"]
                       if p["collection"].startswith("surface:")]
                for role in PREFIX
            }
            if surface["transport"] != surface["dst"]:
                raise ValueError(f"Row {row}: DST and transport HGND surface points differ")
            totals["exact_surface_points"] += len(surface["transport"])
            selected = set()
            for wall in ("tof400", "tof700"):
                mc = {int(p["PointId"]): int(p["Id"]) for p in group["transport", "points"]
                      if p["collection"].startswith(f"{wall}:")}
                owners, stats = wall_protons(mc, hits[row][wall], protons)
                if owners is None:
                    raise ValueError(f"Row {row}: missing TOF hit collection {wall}")
                totals[f"{wall}_hits"] += stats["hits"]
                totals[f"{wall}_unresolved"] += stats["unresolved"]
                selected.update(owners)
            totals["primary_protons_with_any_stored_tof_hit_reference"] += len(selected)
        if totals["events"] != count or any(records for _, records in pending.values()):
            raise ValueError("CSV rows differ from the pinned event range")
    if any(totals[f"{wall}_unresolved"] for wall in ("tof400", "tof700")):
        raise ValueError(f"Unresolved TOF references in paired export: {dict(totals)}")
    return totals


def load_plan(path):
    raw = path.read_bytes()
    plan = json.loads(raw)
    maps = FULL_MAPS if plan.get("full_export_config") == "smash_noabsorber_20261203" else MAPS
    if plan["branch_map_sha256"] != {role: sha(path) for role, path in maps.items()}:
        raise ValueError("Branch maps differ from the inventory plan")
    return plan, maps, sha256(raw).hexdigest()


def run_pair(args, number, plan, maps, plan_sha):
    pair = plan["pairs"][number - 1]
    content = pair["content"]
    key = Path(content)
    if key.is_absolute() or ".." in key.parts or len(key.parts) != 3:
        raise ValueError(f"Invalid content key: {content}")
    output = args.output / content
    result = output / "pair.json"
    if result.exists():
        receipt = json.loads(result.read_bytes())
        if (receipt.get("state"), receipt.get("plan_sha256"), receipt.get("max_events")) != (
            "paired_rows_checked", plan_sha, args.max_events
        ):
            raise FileExistsError(f"Existing pair receipt belongs to a different plan or row range: {result}")
        print(f"Existing checked pair retained: {result}")
        return
    manifests = {}
    for role in maps:
        identity = pair[role]
        current = signature(Path(identity["input"]))
        if any(current[k] != identity[k] for k in ("input", "bytes", "mtime_ns")):
            raise ValueError(f"Input changed after inventory: {identity['input']}")
    for role, config in maps.items():
        identity = pair[role]
        folder = output / role
        if not folder.exists():
            subprocess.run([sys.executable, "-B", str(SCRIPTS / "export_bmn_response.py"),
                            "--input", identity["input"], "--content", content, "--config", str(config),
                            "--max-events", str(args.max_events), "--load-lib", args.load_lib,
                            "--output", str(folder)], check=True)
        manifests[role] = checked_manifest(folder, identity, content, config, args.max_events)
    for field in ("entries_in_file", "entries_processed"):
        if manifests["dst"][field] != manifests["transport"][field]:
            raise ValueError(f"DST and transport disagree on {field}")
    dst_manifest = output / "dst" / "manifest.json"
    hit_path = output / "tof_hits.json"
    if not hit_path.exists():
        temporary = hit_path.with_suffix(".json.part")
        subprocess.run([sys.executable, "-B", str(SCRIPTS / "export_bmn_tof_pilot.py"),
                        "--dst-manifest", str(dst_manifest), "--load-lib", args.load_lib,
                        "--output", str(temporary)], check=True)
        temporary.rename(hit_path)
    hits = read_part(hit_path, dst_manifest.read_bytes(), manifests["dst"])
    count = manifests["dst"]["entries_processed"]
    totals = compare_exports(output / "dst", output / "transport", count, hits["rows"],
                             check_direction=maps == FULL_MAPS)
    write_new_json(result, {"state": "paired_rows_checked", "content": content,
                            "plan_sha256": plan_sha,
                            "input_rows": manifests["dst"]["entries_in_file"], "max_events": args.max_events,
                            "manifest_sha256": {r: sha(output / r / "manifest.json") for r in PREFIX},
                            "surface_and_clock_scope": {
                                "unresolved_surface_rows": manifests["transport"].get("unresolved_surface_geometry_rows"),
                                "transport_event_clock_counts": manifests["transport"]["event_clock_counts"],
                                "dst_clock": "Use the corresponding transport row for the event origin.",
                                "prompt_window_applied": False,
                            },
                            "tof_hits_sha256": sha(hit_path), "counts": totals,
                            "tof_scope": "Primary MC proton with at least one stored reference in TOF400 or TOF700. Additional merged contributors remain unknown."})
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    plan = modes.add_parser("plan")
    plan.add_argument("--simulation-dir", type=Path, default=Path("/scratch2/shabanov/Simulation"))
    plan.add_argument("--output", type=Path, required=True)
    full = modes.add_parser("full-plan", help="Use a frozen paired inventory with the checked HGND geometry and clock")
    full.add_argument("--inventory", type=Path, required=True)
    full.add_argument("--output", type=Path, required=True)
    run = modes.add_parser("run")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--pair", type=int, required=True, help="One-based position in the frozen plan")
    run.add_argument("--through", type=int, help="Last pair in an inclusive serial range")
    run.add_argument("--batch-receipt", type=Path, help="New JSON receipt for the selected range")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--max-events", type=int, required=True, help="Rows per input; 0 means the whole pair")
    run.add_argument("--load-lib", required=True)
    args = parser.parse_args()
    if args.mode == "plan":
        result = make_plan(args.simulation_dir.expanduser().absolute())
        write_new_json(args.output, result)
        print(f"{len(result['pairs'])} usable pathname pairs, {len(result['skipped'])} entries held back")
        return 0 if result["pairs"] else 1
    if args.mode == "full-plan":
        result, _, digest = load_plan(args.inventory)
        if result.get("full_export_config") or not result["pairs"]:
            parser.error("Expected the original nonempty pathname inventory")
        result.update(full_export_config="smash_noabsorber_20261203", source_inventory_sha256=digest,
                      branch_map_sha256={role: sha(path) for role, path in FULL_MAPS.items()})
        write_new_json(args.output, result)
        print(f"Pinned {len(result['pairs'])} available pairs for full export")
        return 0
    if args.max_events < 0:
        parser.error("--max-events cannot be negative")
    plan, maps, digest = load_plan(args.plan)
    start = args.pair
    stop = args.through if args.through is not None else start
    if not 1 <= start <= stop <= len(plan["pairs"]):
        parser.error(f"Require 1 <= --pair <= --through <= {len(plan['pairs'])}")
    if start == stop and args.batch_receipt is None:
        run_pair(args, start, plan, maps, digest)
        return 0
    if args.batch_receipt is None or args.batch_receipt.exists() or not args.batch_receipt.parent.is_dir():
        parser.error("Specify a new --batch-receipt in an existing directory")
    completed, failed = [], []
    for number in range(start, stop + 1):
        try:
            run_pair(args, number, plan, maps, digest)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            failed.append({"number": number, "error": str(exc)})
            print(f"Pair {number}: {exc}", file=sys.stderr, flush=True)
        else:
            completed.append(number)
    write_new_json(args.batch_receipt, {"plan_sha256": digest, "first_pair": start, "last_pair": stop,
                                       "max_events": args.max_events, "completed": completed, "failed": failed})
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
