#!/usr/bin/env python3
"""Replay a pinned SMASH inference scenario and check its accepted export."""

from argparse import ArgumentParser
from pathlib import Path
import platform
import sys
import tomllib

import numpy as np
import torch
import torch_geometric

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from HGNDRecoGNN.scripts import smash_architecture as arch  # noqa: E402
from HGNDRecoGNN.scripts.smash_architecture_reduce import (  # noqa: E402
    KEYS, PredictionSet, candidate_bands,
)

base = arch.base
require = arch.require
sha = arch.prep.sha


def pinned(section, key):
    return arch.read_pinned(ROOT / section[key], section[key + "_sha256"])


def replay(config_path, native_dir, output):
    config_bytes = config_path.read_bytes()
    cfg = tomllib.loads(config_bytes.decode())
    exp, data, weights, op, ref = (
        cfg[k] for k in ("experiment", "data", "weights", "operating_point", "reference")
    )
    model_key, fold, seed = identity = arch.TASKS[ref["task"]]
    require(tuple(exp[k] for k in ("model", "fold", "seed")) == identity, "Config task identity changed")
    require(exp["scope"] == "odd" and exp["device"] == "cpu" and op["energy"] == "raw",
            "This replay supports raw CPU inference for the pinned odd comparison")
    ids = exp["contents"]
    require(ids == sorted(set(ids)), "Content keys must be unique and in scoring order")
    require(sorted(cid.split("/")[0] for cid in ids) == sorted(base.TAGS),
            "The pilot requires one file per SMASH potential")
    prepare_path = ROOT / data["prepare"]
    prepare = pinned(data, "prepare")
    split_path = ROOT / data["split"]
    require(sha(split_path) == data["split_sha256"] == prepare["split_sha256"], "Split changed")
    split = arch.prep.load_split(split_path)
    file_records = {r["content"]: r for r in pinned(data, "spans")["files"]}
    fit, policy = pinned(weights, "fit"), pinned(op, "policy")
    old, acceptance, release = (pinned(ref, k) for k in ("summary", "acceptance", "release"))
    fit_hash = weights["fit_receipt_sha256"]
    fit_acceptance = pinned(weights, "acceptance")
    accepted_fit = fit_acceptance["tasks"][str(ref["task"])]
    publication = accepted_fit["publication"]
    require(acceptance["state"] == fit_acceptance["state"] == "accepted"
            and acceptance["fit_acceptance_sha256"] == weights["acceptance_sha256"]
            and publication["sha256"] == fit_hash
            and publication["publication"]["summary_files"]["summary.json"] == weights["fit_sha256"]
            and accepted_fit["checkpoints"] == fit["checkpoints"]
            and acceptance["tasks"][str(ref["task"])]["summary_sha256"] == ref["summary_sha256"]
            and acceptance["odd_release_sha256"] == old["odd_release_sha256"] == ref["release_sha256"]
            and release["fit_receipt_sha256"][str(ref["task"])] == old["fit_receipt_sha256"] == fit_hash
            and release["frozen_policy_sha256"] == op["policy_sha256"], "Odd release binding failed")
    for record in (fit, old):
        require(tuple(record[k] for k in ("model", "fold", "seed")) == identity
                and record["prepare_summary_sha256"] == data["prepare_sha256"]
                and record["split_sha256"] == data["split_sha256"]
                and record["plan_sha256"] == release["plan_sha256"], "Prepared fit identity changed")
    require(prepare["state"] == old["state"] == fit["state"] == "complete"
            and fit["scientific_seed_complete"] and fit["epochs_committed"] == base.EPOCHS
            and old["test_scope"] == exp["scope"] and old["selection"] == fit["selection"]
            and set(fit["selection"]) == {"e_cls", "e_en"}, "Expected completed raw odd score")
    target = policy["selected_targets"][model_key]
    cut = policy["cuts"][f"{model_key}/{fold}/{seed}"]
    require(cut == old["cuts"][target] == fit["cuts"][target] and np.isfinite(cut),
            "Frozen score cut changed")
    scaler = prepare["scalers"][f"fold_{fold}"]
    require(sha(native_dir / scaler["pickle"]["path"]) == scaler["pickle"]["sha256"]
            and scaler["files"] == fit["train_files"] == split["folds"][fold]["train"],
            "Scaler or its fit population changed")
    for cid in ids:
        require(cid in old["predictions"] and cid in split["folds"][fold]["test"]
                and prepare["files"][cid]["roles"][str(fold)] == "test"
                and file_records[cid]["fold"] == fold, f"Expected nonempty test file: {cid}")

    ledger = ROOT / ref["ledger"]
    require(sha(ledger) == ref["ledger_sha256"], "Accepted hardness ledger changed")
    with np.load(ledger, allow_pickle=False) as z:
        rows = [z["content"].tolist().index(cid) for cid in ids]
        seed_index, model_index = z["seeds"].tolist().index(str(seed)), z["models"].tolist().index(model_key)
        accepted_counts = z["alternative_candidate_counts"][rows, seed_index, model_index]
        mc_counts = z["truth"][rows]

    output.mkdir(parents=True, exist_ok=False)
    (output / "config.toml").write_bytes(config_bytes)
    fit_dir = (ROOT / weights["fit"]).parent / "checkpoints"
    store = base.PackStore(prepare_path, native_dir)
    packs = base.load_packs(store, ids, "B", fold)
    factory = arch.dataset_type(model_key)
    recipe, model, spec, placement = base.build_model(
        seed, factory(packs[ids[0]]), exp["device"], model_key=model_key,
    )
    source = PredictionSet((ROOT / ref["summary"]).parent, old["predictions"], old["cuts"],
                           frozenset(old["empty_after_cuts"]), old["selection"], {})
    frames = {}
    heads = {}
    for head, epoch in fit["selection"].items():
        name = f"checkpoints/{base.epoch_checkpoint_name(epoch)}"
        base.load_epoch(model, fit_dir, epoch, fit["checkpoints"][name], model_key=model_key)
        heads[head] = {cid: base.score_pack(model, spec, placement, pack, dataset_type=factory)
                       for cid, pack in packs.items()}
    for cid, frame in base.combine(heads["e_cls"], heads["e_en"]).items():
        frame["e_pred_raw"] = frame.e_pred
        path = output / "predictions" / f"{cid}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame[base.PREDICTION_COLUMNS].to_csv(path, index=False, float_format="%.9g")
        frames[cid] = {"path": path.relative_to(output).as_posix(), "sha256": sha(path)}
    new_source = PredictionSet(output, frames, {}, frozenset(), old["selection"], {})

    results = {}
    for i, cid in enumerate(ids):
        span = file_records[cid]["processed_span"]
        before, after = source.frame(cid, span), new_source.frame(cid, span)
        fixed = KEYS + ["cl_label", "e_true", "cluster_size"]
        require(len(before) == prepare["files"][cid]["population"]["clusters"],
                f"Candidate count differs from preparation: {cid}")
        require(before[fixed].equals(after[fixed]), f"Candidate order, targets or sizes changed: {cid}")
        errors = {}
        for col in ("cl_score", "e_pred_raw"):
            x, y = before[col].to_numpy(), after[col].to_numpy()
            np.testing.assert_allclose(y, x, atol=arch.ATOL, rtol=arch.RTOL, err_msg=f"{cid} {col}")
            errors[col] = float(np.max(abs(y - x)))
        # One column per accepted band and one row per candidate. Check membership
        # before summing so that migrations cannot cancel in the total.
        old_bands, new_bands = (candidate_bands(
            frame.e_pred_raw.to_numpy()[:, None], (frame.cl_score.to_numpy() > cut)[:, None],
            frame.cl_label.to_numpy(bool)[:, None],
        ) for frame in (before, after))
        np.testing.assert_array_equal(new_bands, old_bands, err_msg=cid)
        np.testing.assert_array_equal(old_bands.sum(axis=0), accepted_counts[i], err_msg=cid)
        results[cid] = {"processed_span": span, "row_interval_half_open": [0, span],
                        "candidates": len(before), "max_abs_error": errors,
                        "pack": prepare["files"][cid]["packs"][f"B/fold_{fold}"],
                        "old_prediction": old["predictions"][cid], "new_prediction": frames[cid],
                        "legacy_cuda": hardness(old_bands.sum(axis=0)),
                        "config_cpu": hardness(new_bands.sum(axis=0)),
                        "geometric_mc": hardness(mc_counts[i])}
    by_tag = {cid.split("/")[0]: row for cid, row in results.items()}
    contrasts = {}
    for numerator, denominator in (("defaultSpot", "zeroSpot"), ("bigSpot", "zeroSpot"),
                                   ("bigSpot", "defaultSpot")):
        contrasts[f"{numerator}/{denominator}"] = {
            method: {band: 100 * (by_tag[numerator][method][band] / by_tag[denominator][method][band] - 1)
                     for band in ("Rn_open", "Rn_bounded")}
            for method in ("legacy_cuda", "config_cpu", "geometric_mc")
        }
    arch.prep.write_json(output / "parity.json", {
        "state": "pass", "scope": "software replay of previously scored odd files",
        "config_sha256": sha(output / "config.toml"), "entry_point_sha256": sha(Path(__file__)),
        "scorer_sha256": sha(Path(base.__file__)), "architecture_sha256": sha(Path(arch.__file__)),
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "torch": str(torch.__version__), "torch_geometric": torch_geometric.__version__,
                        "torch_threads": torch.get_num_threads(), "device": exp["device"]},
        "recipe": recipe, "checkpoints": fit["checkpoints"], "scaler": scaler["pickle"],
        "selection": fit["selection"], "target": target, "cut": cut, "calibration": None,
        "processed_events": sum(row["processed_span"] for row in results.values()),
        "candidates": sum(row["candidates"] for row in results.values()),
        "tolerance": {"atol": arch.ATOL, "rtol": arch.RTOL}, "files": results, "contrasts_percent": contrasts,
    })


def hardness(counts):
    soft, hard, overflow = map(int, counts[:3])
    require(soft > 0, "Rn is undefined without soft counts")
    return {"soft": soft, "hard": hard, "overflow": overflow,
            "Rn_open": (hard + overflow) / soft, "Rn_bounded": hard / soft}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--native-dir", required=True, type=Path, help="Extracted prepare/ directory")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    replay(args.config, args.native_dir, args.output)


if __name__ == "__main__":
    main()
