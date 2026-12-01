#!/usr/bin/env python3
"""Convert a frozen list of ncx ROOT files with explicit content identities."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def run(args):
    rows = json.loads(args.manifest.read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must be a nonempty list of content/input objects")
    names = [row["content"] for row in rows]
    inputs = [Path(row["input"]).absolute() for row in rows]
    if len(set(names)) != len(rows) or len({p.resolve() for p in inputs}) != len(rows):
        raise ValueError("Duplicate content or input in conversion manifest")
    content_paths = {Path(name) for name in names}
    for name in names:
        key = Path(name)
        if (
            key.is_absolute()
            or ".." in key.parts
            or name in ("", ".")
            or str(key) != name
        ):
            raise ValueError(f"Content must be a safe relative key: {name}")
        if content_paths.intersection(key.parents):
            raise ValueError(f"Overlapping content directories: {name}")
    directories = {}
    missing_count = 0
    for source in inputs:
        group = directories.setdefault(
            str(source.parent), {"expected": 0, "present": 0, "missing": []}
        )
        group["expected"] += 1
        if source.is_file():
            group["present"] += 1
        else:
            group["missing"].append(source.name)
            missing_count += 1
    if args.check_inputs or missing_count:
        report = {"files": len(inputs), "missing": missing_count, "directories": directories}
        print(json.dumps(report, indent=2))
    if missing_count:
        message = f"Found {len(inputs) - missing_count} of {len(inputs)} exact input paths."
        if all("historical_input" in row for row in rows):
            message += (
                " This manifest checks historical S286 basenames. For the new "
                "bmnsim production use reports/response_export_20261118/input_bmnsim_pilot_ncx.json "
                "or inventory the actual files with scripts/discover_bmn_response_inputs.py."
            )
        raise SystemExit(message)
    if args.check_inputs:
        return
    for name in names:
        destination = args.output / name
        if destination.exists():
            raise FileExistsError(f"Existing output retained: {destination}")
    failures = []
    for row, source in zip(rows, inputs):
        destination = args.output / row["content"]
        command = [
            sys.executable,
            str(Path(__file__).with_name("export_bmn_response.py")),
            "--input",
            str(source),
            "--content",
            row["content"],
            "--tree",
            args.tree or row.get("tree", "bmndata"),
        ]
        if args.config:
            command.extend(["--config", str(args.config.resolve())])
        if "expected_processed_span" in row:
            command.extend(["--processed-span", str(row["expected_processed_span"])])
        if args.root_init:
            command.extend(["--root-init", str(args.root_init.resolve())])
        for library in args.load_lib:
            command.extend(["--load-lib", library])
        if args.inspect:
            destination.mkdir(parents=True, exist_ok=False)
            command.extend(
                ["--inspect", "--inventory-output", str(destination / "inventory.json")]
            )
        else:
            command.extend(
                ["--max-events", str(args.max_events), "--output", str(destination)]
            )
        result = subprocess.run(command, check=not args.keep_going)
        if result.returncode:
            failures.append({"content": row["content"], "input": str(source), "returncode": result.returncode})
    if failures:
        print(json.dumps({"attempted": len(rows), "failed": failures}, indent=2), file=sys.stderr)
        raise SystemExit(f"{len(failures)} of {len(rows)} inputs failed; see their paths and exit codes above.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tree", help="Override the manifest tree name; use auto for discovery")
    parser.add_argument("--root-init", type=Path)
    parser.add_argument("--load-lib", action="append", default=[])
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument(
        "--keep-going", action="store_true",
        help="Continue to the next input after an exporter failure and return a nonzero final status",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument(
        "--check-inputs", action="store_true",
        help="Check all exact paths in the manifest without loading ROOT or writing files",
    )
    arguments = parser.parse_args()
    if arguments.max_events < 0:
        parser.error("--max-events must be nonnegative")
    if not arguments.check_inputs and arguments.output is None:
        parser.error("--output is required for inspection or conversion")
    run(arguments)
