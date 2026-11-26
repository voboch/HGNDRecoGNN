"""Choose an exploratory GNN target from the archived full-spectrum score."""

from io import BytesIO
import importlib.util
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.insert(0, str(REPORTS / "cluster_context_20261123"))
import compare_reconstruction as rec

shape_spec = importlib.util.spec_from_file_location("archived_shape", HERE / "reduce.py")
shape = importlib.util.module_from_spec(shape_spec)
shape_spec.loader.exec_module(shape)

MODEL = "student_dynedge"


def replay_counts(source, reference, old, policy, targets):
    content, tags, draws, events, edges = (source[key] for key in ("content", "tags", "draws", "events", "edges"))
    _, _, response, records, sidecars, baseline, provenance = rec.pinned_inputs()
    for key, expected in (("content", content), ("tags", tags), ("draws", draws)):
        np.testing.assert_array_equal(old[key], expected)
    for key, expected in (("content", content), ("draws", draws), ("events", events)):
        np.testing.assert_array_equal(response[key], expected)
    np.testing.assert_array_equal(old["seeds"], source["seeds"])
    np.testing.assert_array_equal(old["candidate_count_keys"],
                                  ("soft", "hard", "overflow", "total", "native_positive", "at_soft_floor"))
    np.testing.assert_array_equal(edges, np.arange(41) / 10)
    model = old["models"].tolist().index(MODEL)
    archived_bands = old["alternative_candidate_counts"][:, :, model]
    relevant = np.isin(tags, tuple(shape.SETTINGS.values()))
    counts = np.zeros((len(content), len(rec.SEEDS), len(targets), len(edges) - 1), dtype=np.int64)
    band_counts = np.zeros_like(archived_bands)
    all_cuts = {}
    for fold, seed in sorted(baseline):
        cuts = baseline[fold, seed][1]["cuts"]
        rec.need(set(cuts) == set(targets), f"Validation target grid differs for fold {fold}, seed {seed}")
        np.testing.assert_allclose(cuts[reference], policy["cuts"][f"{MODEL}/{fold}/{seed}"], rtol=0, atol=0)
        all_cuts[f"{fold}/{seed}"] = {target: cuts[target] for target in targets}

    for index in np.flatnonzero(relevant):
        cid = content[index]
        rec.need(events[index] == records[cid]["processed_span"], f"Processed span differs for {cid}")
        sidecar = sidecars[cid]
        fold = sidecar["candidates"]["dynamic_scores"]["evaluation_fold"]
        payload = rec.arch.accepted.checked(rec.KIN / cid / "kinematics.npz", sidecar["output_sha256"])
        with np.load(BytesIO(payload)) as saved:
            native = saved["gnn_native_label"].astype(bool)
            for j, seed in enumerate(rec.SEEDS):
                prefix = f"dynamic_seed_{seed}_"
                energy, score = (saved[prefix + key] for key in ("energy_GeV", "score"))
                selected = score > np.array(list(all_cuts[f"{fold}/{seed}"].values()))[:, None]
                band_counts[index, j] = rec.arch.candidate_bands(energy, selected, native)
                bounded = (energy > .3) & (energy < 4.)
                counts[index, j] = [np.histogram(energy[mask & bounded], edges)[0] for mask in selected]
        np.testing.assert_array_equal(band_counts[index], archived_bands[index], err_msg=cid)
    fixed = counts[relevant, :, targets.index(reference)]
    np.testing.assert_array_equal(fixed, source["gnn"][relevant].sum(axis=2))
    np.testing.assert_array_equal(counts[..., shape.SOFT].sum(axis=-1), band_counts[..., 0])
    np.testing.assert_array_equal(counts[..., shape.HARD].sum(axis=-1), band_counts[..., 1])
    if np.any(np.diff(counts, axis=2) > 0):
        raise ValueError("Cut populations are not nested")
    return counts, band_counts, all_cuts, provenance


def paired_hardness(tallies, include_overflow):
    soft = tallies[..., 0]
    hard = tallies[..., 1] + tallies[..., 2] if include_overflow else tallies[..., 1]
    if np.any((soft <= 0) | (hard <= 0)):
        raise ValueError("Empty hardness band in the replay")
    rn = hard / soft
    return 100 * (rn[:, 1] / rn[:, 0] - 1).mean(axis=1)


def run():
    accepted = rec.read(HERE / "results.json")
    rec.need(rec.sha(Path(shape.__file__)) == accepted["provenance"]["reduction_sha256"],
             "Archived shape reducer differs")
    archive_path = shape.ARCHIVE / "spectrum_counts.npz"
    policy_path = REPORTS / "smash_architecture_20261112/even_result/frozen_policy.json"
    policy = rec.read(policy_path, accepted["provenance"]["policy_sha256"])
    reference = policy["selected_targets"][MODEL]
    targets = tuple(row["target"] for row in policy["scan"][MODEL])
    rec.need(targets == rec.TARGETS and reference == "75", "Registered scan changed")
    old_dir = policy_path.parent
    old_summary = rec.read(old_dir / "summary.json")
    old_sha = old_summary["file_counts_sha256"]
    archive = rec.arch.accepted.checked(archive_path, accepted["provenance"]["spectrum_ledger_sha256"])
    with (np.load(BytesIO(archive)) as source,
          np.load(BytesIO(rec.arch.accepted.checked(old_dir / "file_counts.npz", old_sha))) as old):
        counts, bands, cuts, provenance = replay_counts(source, reference, old, policy, targets)
        ids, tags, draws, events = (source[key] for key in ("content", "tags", "draws", "events"))
        mc = np.broadcast_to(source["mc"][:, None, :2].sum(axis=2), counts[:, :, 0].shape)
        weights = np.vstack((np.ones(len(ids), dtype=int), draws))
        held, assignments = shape.aggregate(np.concatenate((mc[:, :, None], counts), axis=2),
                                            weights, tags, ids)
        np.testing.assert_equal(assignments, {s: accepted["by_setting"][s]["folds"] for s in shape.SETTINGS})
        inventories = held[0, ..., shape.FULL].sum(axis=(0, 4)).tolist()
        regions = held[..., shape.FULL]
        by_seed = shape.score_terms(regions).sum(axis=-1)
        d = by_seed.mean(axis=1)
        delta_mc = d[:, 1:] - d[:, :1]
        method_index = 1 + targets.index(reference)
        reference_index = targets.index(reference)
        archived_metrics = (
            (d[:, 0], accepted["scores_mnat_per_entry"]["full"]["mc"]),
            (d[:, method_index], accepted["scores_mnat_per_entry"]["full"]["gnn"]),
            (delta_mc[:, reference_index], accepted["scores_mnat_per_entry"]["full"]["gnn_minus_mc"]),
        )
        for values, original in archived_metrics:
            for key, value in shape.summary(values).items():
                np.testing.assert_allclose(value, original[key], rtol=0, atol=1e-11)

        band_tallies = np.stack([np.tensordot(weights[:, tags == tag], bands[tags == tag], axes=1)
                                 for tag in shape.SETTINGS.values()], axis=1)
        open_contrast = paired_hardness(band_tallies, include_overflow=True)
        bounded_contrast = paired_hardness(band_tallies, include_overflow=False)
        two_mc = np.stack((held[..., 0, shape.SOFT].sum(axis=-1), held[..., 0, shape.HARD].sum(axis=-1)),
                          axis=-1).sum(axis=1)
        mc_rn = two_mc[..., 1] / two_mc[..., 0]
        mc_c = 100 * (mc_rn[:, 1] / mc_rn[:, 0] - 1).mean(axis=1)
        for i, row in enumerate(policy["scan"][MODEL]):
            expected = row["contrast_percent"]
            np.testing.assert_allclose([open_contrast[0, i], open_contrast[1:, i].std(ddof=1)],
                                       [expected["value"], expected["file_sd"]], rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            [mc_c[0], bounded_contrast[0, reference_index]],
            [accepted["bounded_C90_0_percent"][method]["value"] for method in ("mc", "gnn")],
            rtol=0, atol=1e-11,
        )

    score_cap = d[1:, method_index].std(ddof=1)
    residual_cap = delta_mc[1:, reference_index].std(ddof=1)
    scan = []
    for i, target in enumerate(targets):
        value = d[:, 1 + i]
        stats = shape.summary(value)
        shift = shape.summary(delta_mc[:, i])
        width_ok = stats["sd"] <= score_cap
        shift_ok = abs(shift["value"]) <= residual_cap
        cut_column = [values[target] for values in cuts.values()]
        scan.append({
            "target": int(target), "score_cut_range": [min(cut_column), max(cut_column)],
            "score": stats, "score_by_seed": by_seed[0, :, 1 + i].tolist(),
            "delta_from_archive_mc": shift,
            "delta_from_rn_cut": shape.summary(value - d[:, method_index]),
            "change_in_abs_mc_residual_from_rn_cut": shape.summary(
                np.abs(delta_mc[:, i]) - np.abs(delta_mc[:, reference_index])),
            "width_ok": bool(width_ok), "shift_ok": bool(shift_ok),
            "bounded_C90_0_percent": shape.summary(bounded_contrast[:, i]),
            "bounded_C90_0_minus_mc_pp": shape.summary(bounded_contrast[:, i] - mc_c),
            "bounded_C90_0_change_from_rn_cut_pp": shape.summary(
                bounded_contrast[:, i] - bounded_contrast[:, reference_index]),
            "original_open_C90_0_percent": shape.summary(open_contrast[:, i]),
            "original_open_C90_0_change_from_rn_cut_pp": shape.summary(
                open_contrast[:, i] - open_contrast[:, reference_index]),
            "entries_by_setting_seed": [[row[1 + i] for row in setting] for setting in inventories],
        })
    ranked = sorted(scan, key=lambda r: (-r["score"]["value"], r["target"] != int(reference), r["target"]))
    selected = next(r for r in ranked if r["width_ok"] and r["shift_ok"])
    return {
        "events_by_setting": {s: int(events[tags == tag].sum()) for s, tag in shape.SETTINGS.items()},
        "scored_energy_GeV": [0.3, 4.0], "draws": len(draws), "seeds": list(rec.SEEDS),
        "rn_target": int(reference), "original_rn_width_ceiling_pp": policy["ceiling_file_sd_pp"],
        "shape_target": selected["target"], "unrestricted_shape_target": ranked[0]["target"],
        "shape_score_width_cap": float(score_cap), "shape_abs_mc_residual_cap": float(residual_cap),
        "archive_mc_shape_score": shape.summary(d[:, 0]), "archive_mc_bounded_C90_0": shape.summary(mc_c),
        "scan": scan, "cuts_by_fold_seed": cuts,
        "provenance": provenance | {
            "shape_reference_sha256": rec.sha(HERE / "results.json"),
            "threshold_protocol_sha256": rec.sha(HERE / "threshold_protocol.md"),
            "shape_reducer_sha256": rec.sha(Path(shape.__file__)), "threshold_reducer_sha256": rec.sha(Path(__file__)),
            "spectrum_ledger_sha256": accepted["provenance"]["spectrum_ledger_sha256"],
            "rn_scan_ledger_sha256": old_sha, "policy_sha256": rec.sha(policy_path),
        },
    }


if __name__ == "__main__":
    rec.write(HERE / "threshold_results.json", run())
