#!/usr/bin/env python3
"""Inventory direct NCX production files without loading ROOT or submitting jobs."""

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys


SETTINGS = ("Spot0MeV", "Spot18MeV", "Spot90MeV")


def family(name):
    """Classify filename prefixes only; tree and physics metadata are unchecked."""
    lower = name.lower()
    for prefix in ("bmnsim", "bmndst", "mpddst", "geofile", "geometry", "bmnmc", "mc", "digi"):
        if lower.startswith(prefix):
            return prefix
    prefix = re.match(r"[a-z]+", lower)
    return "unrecognized:" + (prefix.group(0) if prefix else lower.split("_")[0])


def file_status(path):
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            return "not_regular", None
        if info.st_size == 0:
            return "empty", 0
        if not os.access(str(path), os.R_OK):
            return "unreadable", info.st_size
        return "readable_nonempty", info.st_size
    except FileNotFoundError:
        return ("broken_link" if path.is_symlink() else "missing"), None
    except OSError as exc:
        return "unusable: {}".format(exc), None


def inventory(directory, setting, pattern):
    result = {
        "setting": setting,
        "directory": str(directory),
        "source_batch": directory.name,
        "status": "ok",
        "direct_root_count": 0,
        "families": {},
        "root_files": [],
        "unusable_links": [],
        "subdirectories": [],
        "selected_names": [],
    }
    try:
        with os.scandir(str(directory)) as scan:
            entries = sorted(scan, key=lambda entry: entry.name)
    except OSError as exc:
        result["status"] = "inaccessible: {}".format(exc)
        return result
    for entry in entries:
        path = directory / entry.name
        try:
            # Directory symlinks are listed as hints but never traversed.
            if entry.is_dir(follow_symlinks=True):
                result["subdirectories"].append(entry.name)
        except OSError:
            pass
        is_root = entry.name.lower().endswith(".root")
        is_link = entry.is_symlink()
        if not is_root and not is_link:
            continue
        status, size = file_status(path)
        if is_link and status != "readable_nonempty":
            # A directory link is a hint, not an unusable input file.
            if entry.name not in result["subdirectories"]:
                result["unusable_links"].append({"name": entry.name, "status": status})
        if not is_root:
            continue
        product = family(entry.name)
        result["families"].setdefault(product, {"count": 0, "names": []})
        result["families"][product]["count"] += 1
        result["families"][product]["names"].append(entry.name)
        row = {"name": entry.name, "family": product, "status": status, "size_bytes": size}
        if is_link:
            try:
                row["symlink_target"] = os.readlink(str(path))
            except OSError as exc:
                row["symlink_error"] = str(exc)
        result["root_files"].append(row)
        if fnmatch.fnmatchcase(entry.name.lower(), pattern.lower()):
            result["selected_names"].append(entry.name)
    result["direct_root_count"] = len(result["root_files"])
    return result


def _digest(path):
    """Stream only explicitly requested copy conflicts; detect concurrent changes."""
    with path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    signature = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                              info.st_ctime_ns)
    if signature(before) != signature(after) or signature(after) != signature(path.stat()):
        raise OSError("input changed while verifying copies: {}".format(path))
    return digest.hexdigest()


def manifest_rows(inventories, require_all=False, verify_copies=False, diagnostics=None):
    """Preserve batch keys and deduplicate only confirmed identical inputs.

    diagnostics receives duplicate_inputs, including all paths and verification status.
    No file contents are read unless verify_copies is explicitly enabled.
    """
    full, pilot, errors, candidates = [], [], [], []
    for index, item in enumerate(inventories):
        selected = set(item["selected_names"])
        usable = 0
        if item["status"] != "ok":
            errors.append("{}: {}".format(item["directory"], item["status"]))
        for source in item["root_files"]:
            if source["name"] not in selected:
                continue
            path = Path(item["directory"]) / source["name"]
            if source["status"] != "readable_nonempty":
                if require_all:
                    errors.append("{}: {}".format(path, source["status"]))
                continue
            try:
                info = path.stat()
                resolved = str(path.resolve())
            except OSError as exc:
                errors.append("{}: {}".format(path, exc))
                continue
            usable += 1
            batch = item.get("source_batch", path.parent.name)
            row = {
                "content": "ncx_{}/spot{}/{}".format(
                    batch, item["setting"][4:-3], source["name"]),
                "input": str(path), "source_paths": [str(path)],
                "tree": "auto", "source_batch": batch,
                "setting": item["setting"], "family": source["family"],
                "source_mapping_status": "Discovered path; ROOT structure, event parity and historical membership unchecked.",
            }
            candidates.append({"row": row, "inventory": index,
                               "logical": (item["setting"], source["name"]),
                               "resolved": resolved,
                               "inode": ((info.st_dev, info.st_ino)
                                         if getattr(info, "st_ino", 0) > 0
                                         and getattr(info, "st_dev", None) is not None else None),
                               "size_bytes": info.st_size})
        if not usable:
            errors.append("{}: no readable nonempty input matches the pattern".format(item["directory"]))

    # Merge physical aliases first; a missing/zero inode is not an identity.
    parents = list(range(len(candidates)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def merge(first, second):
        parents[root(second)] = root(first)

    seen = {}
    logical_groups = {}
    for index, candidate in enumerate(candidates):
        logical_groups.setdefault(candidate["logical"], []).append(index)
        for kind in ("resolved", "inode"):
            value = candidate[kind]
            if value is None:
                continue
            key = (kind, value)
            if key in seen:
                merge(seen[key], index)
            else:
                seen[key] = index

    duplicates = []
    hashes = {}
    # Equal basenames are associations, not proof of identity. Distinct content
    # remains eligible under its own batch key, even when verification is omitted.
    for indices in logical_groups.values():
        representatives = {}
        for index in indices:
            representatives.setdefault(root(index), index)
        if len(representatives) < 2:
            continue
        record = {"paths": [candidates[i]["row"]["input"] for i in indices],
                  "size_bytes": [candidates[i]["size_bytes"] for i in indices]}
        sizes = set(record["size_bytes"])
        if not verify_copies:
            record["status"] = ("different_sizes" if len(sizes) > 1 else "unverified_copies")
        else:
            try:
                by_size = {}
                for identity, index in representatives.items():
                    by_size.setdefault(candidates[index]["size_bytes"], []).append((identity, index))
                matched = False
                for same_size in by_size.values():
                    if len(same_size) < 2:
                        continue
                    by_digest = {}
                    for identity, index in same_size:
                        if identity not in hashes:
                            hashes[identity] = _digest(Path(candidates[index]["row"]["input"]))
                        digest = hashes[identity]
                        if digest in by_digest:
                            merge(by_digest[digest], index)
                            matched = True
                        else:
                            by_digest[digest] = index
                record["sha256"] = [hashes.get(root(i)) for i in indices]
                remaining = {root(i) for i in indices}
                record["status"] = ("identical_copies" if len(remaining) == 1 else
                                    "partially_identical_copies" if matched else
                                    "different_sizes" if len(sizes) > 1 else "different_bytes")
            except OSError as exc:
                record["status"] = "verification_failed"
                record["error"] = str(exc)
                errors.append("Cannot verify {}: {}".format(", ".join(record["paths"]), exc))
        duplicates.append(record)

    groups = {}
    for index, candidate in enumerate(candidates):
        groups.setdefault(root(index), []).append(candidate)
    pilot_inventories = set()
    for group in groups.values():
        group.sort(key=lambda c: (c["row"]["source_batch"] != "0_1000", c["inventory"], c["row"]["input"]))
        chosen = group[0]
        paths = [candidate["row"]["input"] for candidate in group]
        chosen["row"]["source_paths"] = paths
        if len(group) > 1:
            record = {"paths": paths, "size_bytes": [c["size_bytes"] for c in group],
                      "status": "identical_inputs", "retained_input": chosen["row"]["input"]}
            if len({c["row"]["setting"] for c in group}) > 1:
                record["status"] = "ambiguous_setting_alias"
                record.pop("retained_input")
                errors.append("Same physical input has different settings: {}".format(", ".join(paths)))
                duplicates.append(record)
                continue
            duplicates.append(record)
            chosen["row"]["source_aliases"] = paths[1:]
        full.append(chosen["row"])
        if chosen["inventory"] not in pilot_inventories:
            pilot.append(chosen["row"])
            pilot_inventories.add(chosen["inventory"])
    if diagnostics is not None:
        diagnostics["duplicate_inputs"] = duplicates
    return pilot, full, errors


def write_new_json(path, value):
    # Exclusive creation preserves any existing report or manifest, including links.
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-dir", type=Path, default=Path("/scratch2/shabanov/Simulation"))
    parser.add_argument("--pattern", default="*.root", help="Case-insensitive direct basename glob (default: all direct .root files, including mixed or unknown families; use bmnsim*.root for MC export only)")
    parser.add_argument("--spot", action="append", choices=("0", "18", "90"), help="Only scan this setting; repeat to select several (default: all three)")
    parser.add_argument("--report", type=Path, help="Save detailed inventory JSON and print a compact summary; otherwise print full JSON")
    parser.add_argument("--pilot-manifest", type=Path, help="New export manifest: first distinct usable matching file per source directory, sorted by name")
    parser.add_argument("--full-manifest", type=Path, help="New export manifest: all matching files in the selected settings; fails if any selected file is unusable")
    parser.add_argument("--verify-copies", action="store_true", help="With --full-manifest, stream SHA-256 only for equal-sized duplicate candidates; no hashing by default")
    args = parser.parse_args()
    if args.verify_copies and args.full_manifest is None:
        parser.error("--verify-copies requires --full-manifest")
    if "/" in args.pattern or not args.pattern:
        parser.error("--pattern must be a nonempty basename glob without '/'")
    base = args.simulation_dir.expanduser().absolute()
    settings = ["Spot{}MeV".format(spot) for spot in dict.fromkeys(args.spot)] if args.spot else SETTINGS
    inventories = [inventory(
        base / ("Smash_XeCs_2870MeV_{}_NoAbsorber".format(setting)) / batch,
        setting, args.pattern) for setting in settings
        for batch in (("0_1000", "500_1000") if setting == "Spot90MeV" else ("0_1000",))]
    diagnostics = {}
    pilot, full, errors = manifest_rows(
        inventories, require_all=args.full_manifest is not None,
        verify_copies=args.verify_copies, diagnostics=diagnostics)
    report = {
        "simulation_dir": str(base), "pattern": args.pattern,
        "scope": "All direct .root entries matching the case-insensitive pattern, regardless of family, run or ordinal; 0_1000 for spots 0/18/90 and 500_1000 only for spot 90 (subject to --spot). Subdirectories are not scanned.",
        "coverage": "Full manifest includes every readable selected entry after confirmed-identity deduplication. Distinct or unverified same-name files retain separate batch keys; source_paths records every associated path. Pilot sampling does not restrict full coverage. Filename families identify products, not independent event samples.",
        "validation": "Filesystem stat and OS read-access checks; ROOT/tree/event checks and historical membership unchecked. File contents read only for duplicate candidates when --verify-copies is enabled.",
        "verify_copies": args.verify_copies, "duplicate_inputs": diagnostics["duplicate_inputs"],
        "settings": inventories, "selection_errors": errors,
        "pilot_files": len(pilot), "selected_files": len(full),
        "pilot_selection": "First distinct readable nonempty matching basename per source directory; aliases are represented once, preferring 0_1000. Unusable files remain in the inventory.",
    }
    if args.report is None:
        print(json.dumps(report, indent=2))
    else:
        for item in inventories:
            print("{}/{}: {}; {} direct ROOT entries; {} pattern matches".format(
                item["setting"], item["source_batch"], item["status"], item["direct_root_count"], len(item["selected_names"])))
            for product, group in sorted(item["families"].items()):
                # Three examples keep console output bounded; JSON retains every name.
                print("  {}: {}; examples: {}".format(product, group["count"], ", ".join(group["names"][:3])))
        for error in errors[:3]:
            print("Selection: " + error)
        if len(errors) > 3:
            print("{} more selection errors are recorded in the report".format(len(errors) - 3))
    manifests_requested = args.pilot_manifest is not None or args.full_manifest is not None
    outputs = [(args.report, report)]
    if manifests_requested and not errors:
        outputs.extend([(args.pilot_manifest, pilot), (args.full_manifest, full)])
    # Preflight all output paths before creating any file.
    paths = [path.expanduser().absolute() for path, _ in outputs if path is not None]
    if len(set(paths)) != len(paths):
        parser.error("Output paths must be distinct")
    for path in paths:
        if os.path.lexists(str(path)):
            parser.error("Existing output retained: {}".format(path))
        if not path.parent.is_dir():
            parser.error("Output parent directory is missing: {}".format(path.parent))
    for path, value in outputs:
        if path is not None:
            try:
                write_new_json(path.expanduser().absolute(), value)
                print("Saved {}".format(path.expanduser().absolute()), file=sys.stderr)
            except OSError as exc:
                parser.exit(1, "Cannot write {}: {}\n".format(path, exc))
    if errors:
        if manifests_requested:
            print("No manifests written: resolve selection_errors in the inventory.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
