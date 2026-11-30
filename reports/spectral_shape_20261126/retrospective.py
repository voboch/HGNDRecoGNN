"""Replay two frozen cuts on the accepted retrospective predictions and CSVs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import smash_architecture_reduce as arch
from audit_smash_sources import HITS, VACS, read_csv

spec = importlib.util.spec_from_file_location("archived_shape", HERE / "reduce.py")
shape = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shape)

CAMPAIGN = HERE.parent / "smash_architecture_20261112"
ARCH_ACCEPT = "c0281f3fa349f6d4306a0f09bb6a0dc96d53c8a8fdac3e6c8905031e7570e864"
SCORE_ACCEPT = "1513c7b39e4a969926c48444703b1fa1324032b74e6bef1456f99c9a60dd94b0"
MODEL = "student_dynedge"
TARGETS = ("70", "75")
EDGES = np.arange(41) / 10  # Same 100 MeV bins as the development replay.


def extract_links(archives, raw_dir):
    extractor = HERE.parent / "background_topology_20261124/composition_extract.py"
    extract_spec = importlib.util.spec_from_file_location("archived_links", extractor)
    extract_module = importlib.util.module_from_spec(extract_spec)
    extract_spec.loader.exec_module(extract_module)
    plan = arch.read_json(arch.ODD / "plan.json",
                          "ca5261eca36567c661f2ccea945da3f3fbd6bf89af6d9883aa3a5810269140b3")
    tokens = {tag: {} for tag in shape.SETTINGS.values()}
    for record in plan["files"]:
        tag, series, part = record["content"].split("/")
        if tag in tokens:
            for kind in ("hits", "vacs"):
                name = f"{part}_{kind}.csv"
                tokens[tag][series, name] = (f"{record['content']}/{name}", record["sha256"][kind])

    def extract(tag):
        archive = archives / f"smash_xecs_2.87gev_hardSkyrme_{tag}.tar.gz"
        return extract_module.extract(archive, tokens[tag], raw_dir)

    with ThreadPoolExecutor(max_workers=len(tokens)) as pool:
        outcomes = {key: row for result in pool.map(extract, tokens) for key, row in result.items()}
    (raw_dir / "extraction.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    arch.require(all(row["state"] == "accepted" for row in outcomes.values()),
                 f"Missing or mismatched CSVs: {raw_dir / 'extraction.json'}")


def linked_counts(record, raw_dir):
    cid, span = record["content"], record["processed_span"]
    folder = raw_dir / cid
    tables = []
    for kind, columns in (("hits", HITS), ("vacs", VACS)):
        path = folder / f"{folder.name}_{kind}.csv"
        arch.require(arch.sha(path) == record["sha256"][kind], f"{cid}: {kind} SHA changed")
        tables.append(read_csv(path, columns))
    hits, links = tables
    cells = hits.loc[hits.Row.between(0, span - 1) & (hits.fELoss > 0), ["Row", "Instance"]]
    linked = cells.merge(links, on=["Row", "Instance"], validate="one_to_one")
    arch.require(len(linked) == len(cells), f"{cid}: missing positive cell links")
    neutron = linked.loc[linked.Side.isin([5, 6]) & (linked.PDG == 2112) & (linked.Id >= 0),
                         ["Row", "Id", "Ekin", "fMotherId"]].drop_duplicates()
    energy, parent = neutron.Ekin.to_numpy(), neutron.fMotherId.to_numpy()
    arch.require(not neutron.duplicated(["Row", "Id"]).any()
                 and (np.isfinite(energy) & (energy >= 0)).all()
                 and np.isfinite(parent).all() and (parent >= -1).all(),
                 f"{cid}: inconsistent MC track energy or origin")
    groups = [energy[parent == -1], energy[parent >= 0]]
    counts = np.stack([np.histogram(values[values < EDGES[-1]], EDGES)[0] for values in groups])
    overflows = np.asarray([(values >= EDGES[-1]).sum() for values in groups])
    np.testing.assert_array_equal(counts.sum(axis=1) + overflows, [len(values) for values in groups])
    return counts, overflows


def build_ledger(raw_dir, output, workers):
    accepted = arch.read_json(CAMPAIGN / "odd_acceptance_20261116.json", ARCH_ACCEPT)
    summary = arch.read_json(CAMPAIGN / "odd_result/summary.json", accepted["summary_sha256"])
    ledger = CAMPAIGN / "odd_result/file_counts.npz"
    arch.require(accepted["state"] == "accepted" and summary["state"] == "complete"
                 and accepted["ledger_sha256"] == summary["file_counts_sha256"],
                 "Retrospective ledger acceptance changed")
    release_sha = accepted["odd_release_sha256"]
    release = arch.read_json(CAMPAIGN / "odd_release_20261116.json", release_sha)
    policy = arch.read_json(CAMPAIGN / "even_result/frozen_policy.json",
                            accepted["frozen_policy_sha256"])
    arch.require(release["frozen_policy_sha256"] == accepted["frozen_policy_sha256"]
                 and policy["selected_targets"][MODEL] == "75", "Frozen policy changed")
    bundle_dir = ROOT / "results/smash_architecture_20261112/score_odd_accepted"
    acceptance = arch.read_json(CAMPAIGN / "score_odd_acceptance_20261116.json", SCORE_ACCEPT)
    bundles = [bundle_dir / Path(task["bundle"]).name for task in acceptance["tasks"].values()]
    for bundle, task in zip(bundles, acceptance["tasks"].values(), strict=True):
        arch.require(arch.sha(bundle / "summary.json") == task["summary_sha256"], str(bundle))
    ids, tags, weights, records, folds, geom, models = arch.inputs("odd", bundles, False, release, release_sha)
    keep = np.flatnonzero(np.isin(tags, tuple(shape.SETTINGS.values())))
    spans = np.asarray([records[cid]["processed_span"] for cid in ids])
    with np.load(BytesIO(arch.accepted.checked(ledger, accepted["ledger_sha256"]))) as old:
        for key, expected in (("content", ids), ("tags", tags), ("draws", weights[1:]),
                              ("truth", geom), ("seeds", arch.SEEDS)):
            np.testing.assert_array_equal(old[key], expected, err_msg=key)
        model_index = old["models"].tolist().index(MODEL)
        historical = np.stack([old[name][keep, :, model_index] for name in
                               ("candidate_counts", "alternative_candidate_counts")], axis=2)

    cuts = {}
    for fold in arch.FOLDS:
        for seed in arch.SEEDS:
            identity = f"{MODEL}/{fold}/{seed}"
            prediction = models[MODEL, fold, seed]
            arch.require(summary["identities"][identity] == prediction.provenance | {
                "selection": prediction.selection, "cuts": prediction.cuts}, f"{identity}: model identity")
            selection = [prediction.cuts[target] for target in TARGETS]
            arch.require(selection[0] < selection[1] == policy["cuts"][identity], f"{identity}: cuts")
            cuts[fold, seed] = np.array(selection)

    def analyze(item):
        i, index = item
        cid = ids[index]
        record = records[cid]
        fold = folds[cid]
        mc, overflow = linked_counts(record, raw_dir)
        gnn, bands = [], []
        for seed in arch.SEEDS:
            frame = models[MODEL, fold, seed].frame(cid, spans[index])
            energy = frame.e_pred_raw.to_numpy()
            selected = frame.cl_score.to_numpy() > cuts[fold, seed][:, None]
            bands.append(arch.candidate_bands(energy, selected, frame.cl_label.to_numpy(bool)))
            bounded = (energy > .3) & (energy < 4)
            gnn.append([np.histogram(energy[mask & bounded], EDGES)[0] for mask in selected])
        np.testing.assert_array_equal(bands, historical[i], err_msg=cid)
        return mc, overflow, gnn, bands

    with ThreadPoolExecutor(max_workers=workers) as pool:
        mc, overflow, gnn, bands = map(np.stack, zip(*pool.map(analyze, enumerate(keep)), strict=True))
    np.testing.assert_array_equal(gnn[..., shape.SOFT].sum(axis=-1), bands[..., 0])
    np.testing.assert_array_equal(gnn[..., shape.HARD].sum(axis=-1), bands[..., 1])
    arch.require((gnn[:, :, 0] >= gnn[:, :, 1]).all(), "Tighter cut increases a bin count")
    np.savez_compressed(output, content=ids[keep], tags=tags[keep], draws=weights[1:, keep],
                        events=spans[keep], edges=EDGES, seeds=arch.SEEDS, targets=[70, 75],
                        mc=mc, mc_overflow=overflow, gnn=gnn, gnn_bands=bands,
                        geometric_bands=geom[keep])
    return {
        "architecture_summary_sha256": accepted["summary_sha256"],
        "architecture_ledger_sha256": accepted["ledger_sha256"],
        "policy_sha256": accepted["frozen_policy_sha256"], "release_sha256": release_sha,
        "score_acceptance_sha256": SCORE_ACCEPT, "architecture_acceptance_sha256": ARCH_ACCEPT,
        "raw_plan_sha256": arch.sha(arch.ODD / "plan.json"),
        "cuts_by_fold_seed": {f"{f}/{s}": v.tolist() for (f, s), v in cuts.items()},
        "prediction_summary_sha256": {
            f"{f}/{s}": models[MODEL, f, s].provenance["summary_sha256"] for f, s in cuts},
    }


def paired(values):
    mc, t70, t75 = values.T
    return {name: shape.summary(column) for name, column in (
        ("mc", mc), ("70", t70), ("75", t75), ("70_minus_75", t70 - t75),
        ("70_minus_mc", t70 - mc), ("75_minus_mc", t75 - mc),
        ("abs_70_minus_abs_75", abs(t70 - mc) - abs(t75 - mc)),
    )}


def summarize(path):
    with np.load(path) as data:
        content, tags, draws, events = (data[name] for name in ("content", "tags", "draws", "events"))
        weights = np.vstack((np.ones(len(tags), dtype=int), draws))
        gnn = data["gnn"]
        mc = np.broadcast_to(data["mc"].sum(axis=1)[:, None, None, :], gnn[:, :, :1].shape)
        held, folds = shape.aggregate(np.concatenate((mc, gnn), axis=2), weights, tags, content)
        full = shape.score_terms(held[..., shape.FULL]).sum(axis=-1)
        two = np.stack((held[..., shape.SOFT].sum(axis=-1), held[..., shape.HARD].sum(axis=-1)), axis=-1)
        two_score = shape.score_terms(two).sum(axis=-1)
        mc_bands = np.column_stack((data["mc"][..., shape.SOFT].sum(axis=(1, 2)),
                                    data["mc"][..., shape.HARD].sum(axis=(1, 2)),
                                    data["mc_overflow"].sum(axis=1)))
        geometric = data["geometric_bands"]
        control = np.broadcast_to(np.stack((mc_bands, geometric), axis=1)[:, None],
                                  (*gnn.shape[:2], 2, 3))
        bands = np.concatenate((control, data["gnn_bands"][..., :3]), axis=2)
        summed = np.stack([np.tensordot(weights[:, tags == tag], bands[tags == tag], axes=1)
                           for tag in shape.SETTINGS.values()], axis=1)

    out = {"events": {s: int(events[tags == tag].sum()) for s, tag in shape.SETTINGS.items()},
           "bootstrap_draws": len(draws), "template_folds": folds,
           "full_D_mnat_per_entry": paired(full.mean(axis=1)),
           "full_D_by_seed_mnat_per_entry": full[0].T.tolist(),
           "two_count_D_mnat_per_entry": paired(two_score.mean(axis=1)),
           "full_minus_two_D_mnat_per_entry": paired((full - two_score).mean(axis=1)),
           "band_counts_by_setting_seed": summed[0].tolist(),
           "band_count_methods": ["mc_linked", "mc_geometric", "70", "75"]}
    for name, hard in (("bounded", summed[..., 1]), ("open", summed[..., 1] + summed[..., 2])):
        hardness = hard / summed[..., 0]
        contrast = 100 * (hardness[:, 1] / hardness[:, 0] - 1)
        regular = contrast.mean(axis=1)
        out[name] = {
            "Rn": {setting: {method: shape.summary(hardness[:, i, :, j].mean(axis=1))
                            for j, method in enumerate(out["band_count_methods"])}
                   for i, setting in enumerate(shape.SETTINGS)},
            "C_percent": paired(regular[:, [0, 2, 3]]),
            "C_geometric_control_percent": paired(regular[:, [1, 2, 3]]),
            "C_by_seed_percent": contrast[0].T.tolist(),
            "Rn_linked_pairs": {setting: paired(hardness[:, i].mean(axis=1)[:, [0, 2, 3]])
                                for i, setting in enumerate(shape.SETTINGS)},
        }
        accepted = arch.read_json(HERE.parent / "final_model_comparison_20261117/odd.json",
                                  "cf95297756a984aa1441591c92b7fbabc6c614855cfb8f82e583cf42ab50ff30")
        window = "within_reach" if name == "bounded" else "open_upper"
        for cut, key in (("70", "raw70"), ("75", "raw75_frozen")):
            old = accepted["cases"][key][window]["contrasts"]["90/0"]
            for stat, original in ((cut, old["gnn"]), ("mc", old["mc"]),
                                   (f"{cut}_minus_mc", old["gnn_minus_mc"])):
                np.testing.assert_allclose(list(out[name]["C_geometric_control_percent"][stat].values()),
                                           [original[k] for k in ("value", "file_sd", "q16", "q84")],
                                           atol=1e-11, rtol=0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="SHA-verified hit/link CSVs, organized by content ID")
    parser.add_argument("--archives", type=Path, help="Extract required CSVs here from the two backups")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.archives is not None:
        args.raw.mkdir(parents=True, exist_ok=True)
        extract_links(args.archives, args.raw)
    ledger = args.output / "retrospective_counts.npz"
    provenance = build_ledger(args.raw, ledger, args.workers)
    results = summarize(ledger)
    results["provenance"] = provenance | {
        "ledger_sha256": arch.sha(ledger), "protocol_sha256": arch.sha(HERE / "retrospective_protocol.md"),
        "reducer_sha256": arch.sha(Path(__file__)), "shape_reducer_sha256": arch.sha(HERE / "reduce.py"),
    }
    (args.output / "retrospective_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
