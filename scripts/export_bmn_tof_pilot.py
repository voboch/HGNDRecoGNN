#!/usr/bin/env python3
"""Export reconstructed TOF hit references for completed DST exports."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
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


def accepted_input(manifest):
    path = Path(manifest["input"])
    info = path.stat()
    if (info.st_size, info.st_mtime_ns) != (manifest["input_bytes"], manifest["input_mtime_ns"]):
        raise ValueError(f"{path}: input differs from the accepted DST")
    return path


def export_hits(manifest_path, library):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest["state"] != "complete" or not 0 < manifest["entries_processed"] <= manifest["entries_in_file"]:
        raise ValueError(f"{manifest_path}: expected a complete DST export with a valid row range")
    path = accepted_input(manifest)
    print(f"Opening accepted DST: {path.name}", file=sys.stderr, flush=True)
    tof_library = str(Path(library).with_name("libTOF1.so"))
    root, source, tree = open_input(SimpleNamespace(
        input=path, tree=manifest["tree"], load_lib=[library, tof_library], root_init=None,
    ))
    print(f"Opened tree {manifest['tree']} in {path.name}", file=sys.stderr, flush=True)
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
        print(f"Read {len(rows)} TOF rows in {path.name}", file=sys.stderr, flush=True)
    finally:
        source.Close()
    accepted_input(manifest)
    print(f"Closed {path.name}", file=sys.stderr, flush=True)
    return {
        "content": manifest["content"],
        "dst_manifest_sha256": sha256(raw).hexdigest(),
        "merged_contributions_inspected": False,
        "rows": rows,
    }


def write_json(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_part(part, raw, manifest):
    result = json.loads(part.read_bytes())
    if (result["content"] != manifest["content"]
            or result["dst_manifest_sha256"] != sha256(raw).hexdigest()
            or [row["Row"] for row in result["rows"]] != list(range(manifest["entries_processed"]))):
        raise ValueError(f"{part}: TOF export does not match the accepted DST rows")
    return result


def export_pilot(args):
    inputs = json.loads(args.inputs.read_bytes())
    if not inputs or len({item["content"] for item in inputs}) != len(inputs):
        raise ValueError("Expected a nonempty list of distinct DST inputs")
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    exports = []
    failures = []
    for index, item in enumerate(inputs, 1):
        manifest_path = args.dst_export_root / item["content"] / "manifest.json"
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        if manifest["entries_processed"] != 100:
            raise ValueError(f"{manifest_path}: expected 100 pilot rows")
        if (manifest["content"], manifest["input"]) != (item["content"], item["input"]):
            raise ValueError(f"{manifest_path}: accepted DST differs from the pilot inputs")
        part = parts / f"{index:02}.json"
        if part.exists():
            accepted_input(manifest)
            exports.append(read_part(part, raw, manifest))
            print(f"Reused verified TOF export: {part}", file=sys.stderr, flush=True)
            continue

        # A fresh process prevents ROOT state from carrying over between DSTs.
        with TemporaryDirectory(dir=parts) as work:
            temporary = Path(work) / "export.json"
            command = [sys.executable, "-B", __file__, "--dst-manifest", str(manifest_path),
                       "--load-lib", args.load_lib, "--output", str(temporary)]
            worker = subprocess.run(command, check=False)
            if worker.returncode:
                failures.append({"input": item["input"], "returncode": worker.returncode})
                continue
            result = read_part(temporary, raw, manifest)
            os.link(temporary, part)
        exports.append(result)
        print(f"Saved TOF export: {part}", file=sys.stderr, flush=True)

    if failures:
        print(json.dumps({"saved": len(exports), "expected": len(inputs), "failed": failures},
                         indent=2), file=sys.stderr)
        raise SystemExit(f"Incomplete TOF pilot. Individual exports retained in {parts}")
    result = {
        "state": "complete",
        "scope": "The stored TOF hit reference identifies its primary MC point after joining to paired transport. FairLink contributors of merged hits were not read.",
        "exports": exports,
    }
    with TemporaryDirectory(dir=parts) as work:
        temporary = Path(work) / "pilot.json"
        write_json(temporary, result)
        os.link(temporary, args.output)
    print(f"Saved complete TOF pilot: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inputs", type=Path)
    mode.add_argument("--dst-manifest", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--dst-export-root", type=Path)
    parser.add_argument("--load-lib", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Existing output retained: {args.output}")
    if args.dst_manifest:
        write_json(args.output, export_hits(args.dst_manifest, args.load_lib))
        return
    if not args.dst_export_root:
        parser.error("--dst-export-root is required with --inputs")
    export_pilot(args)


if __name__ == "__main__":
    main()
