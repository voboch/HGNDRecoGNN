"""Compare 90/0 shape and bounded hardness from the accepted development ledger."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "secondary_neutron_hardness_20261124/results"
METHODS = ("mc", "rules", "gnn")
SETTINGS = {"0": "zeroSpot", "90": "bigSpot"}
FOLDS = 5  # Four folds fit each template, one scores it.
# These exact exported edges preserve the established soft boundary and
# retain the onset of the rise near 2 GeV inside the diagnostic middle band.
SOFT, MIDDLE, TAIL = slice(3, 10), slice(10, 25), slice(25, 40)
FULL, HARD = slice(3, 40), slice(20, 40)
PRIOR = .5  # Jeffreys multinomial pseudocount, shared by every template.


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def summary(draws):
    low, high = np.quantile(draws[1:], (.16, .84))
    return dict(value=float(draws[0]), sd=float(draws[1:].std(ddof=1)),
                q16=float(low), q84=float(high))


def compare_methods(scores):
    mean = scores.mean(axis=1)
    return {method: summary(mean[:, index]) for index, method in enumerate(METHODS)} | {
        "gnn_minus_rules": summary(mean[:, 2] - mean[:, 1]),
        "gnn_minus_mc": summary(mean[:, 2] - mean[:, 0]),
        "rules_minus_mc": summary(mean[:, 1] - mean[:, 0]),
        "gnn_by_seed": scores[0, :, 2].tolist(),
    }


def aggregate(counts, weights, tags, ids):
    # Bootstrap replicas inherit the fixed fold of the original block.
    result = []
    assignments = {}
    for setting, tag in SETTINGS.items():
        ordered = sorted(np.flatnonzero(tags == tag),
                         key=lambda i: sha256(ids[i].encode()).digest())
        blocks = [np.asarray(ordered[fold::FOLDS]) for fold in range(FOLDS)]
        assignments[setting] = [[str(ids[i]) for i in index] for index in blocks]
        result.append(np.stack([np.tensordot(weights[:, index], counts[index], axes=1)
                                for index in blocks], axis=1))
    # draw, fold, setting, seed, method, energy bin
    return np.stack(result, axis=2), assignments


def score_terms(held):
    total = held.sum(axis=1)
    train = total[:, None] - held + PRIOR
    template = train / train.sum(axis=-1, keepdims=True)
    log_ratio = np.log(template[:, :, 1] / template[:, :, 0])
    # The same classifier score is averaged separately in the two settings.
    per_setting = (held * log_ratio[:, :, None]).sum(axis=1) / total.sum(axis=-1, keepdims=True)
    return 1000 * (per_setting[:, 1] - per_setting[:, 0])


def reduce():
    manifest_path = ARCHIVE / "spectrum_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source = ARCHIVE / "spectrum_counts.npz"
    source_sha = digest(source)
    if source_sha != manifest["provenance"]["spectrum_ledger_sha256"]:
        raise ValueError("Archived spectra changed")
    policy = HERE.parent / "smash_architecture_20261112/even_result/frozen_policy.json"
    policy_sha = digest(policy)
    if (policy_sha != manifest["provenance"]["policy_sha256"]
            or json.loads(policy.read_text())["selected_targets"]["student_dynedge"] != "75"):
        raise ValueError("Working point changed")
    with np.load(source) as saved:
        edges, ids, events, tags, draws = (saved[key] for key in ("edges", "content", "events", "tags", "draws"))
        seeds = saved["seeds"].tolist()
        np.testing.assert_array_equal(edges, np.arange(41) / 10)
        np.testing.assert_array_equal(saved["mc_categories"], ("primary", "secondary", "unknown_parent"))
        if saved["mc"][:, 2].any() or len(set(ids)) != len(ids):
            raise ValueError("Unresolved MC origin or duplicate blocks")
        mc = saved["mc"][:, :2].sum(axis=1)
        rules = saved["rules"].sum(axis=1)
        gnn = saved["gnn"].sum(axis=2)
        counts = np.stack((np.broadcast_to(mc[:, None], gnn.shape),
                           np.broadcast_to(rules[:, None], gnn.shape), gnn), axis=2)
    if events.sum() != manifest["events"] or len(draws) != manifest["bootstrap_draws"] or seeds != manifest["seeds"]:
        raise ValueError("Archive inventory changed")
    for tag in SETTINGS.values():
        selection = tags == tag
        np.testing.assert_array_equal(draws[:, selection].sum(axis=1), np.full(len(draws), selection.sum()))
    weights = np.vstack((np.ones(len(ids), dtype=int), draws))
    held, assignments = aggregate(counts, weights, tags, ids)
    full = held[..., FULL]
    two = np.stack((held[..., SOFT].sum(axis=-1), held[..., HARD].sum(axis=-1)), axis=-1)
    variants = {
        "full": full, "without_middle": held[..., np.r_[3:10, 25:40]],
        "without_tail": held[..., 3:25], "two_band": two,
    }
    full_terms = score_terms(full)
    full_score = full_terms.sum(axis=-1)
    scores = {}
    for name, sample in variants.items():
        score = score_terms(sample).sum(axis=-1)
        scores[name] = compare_methods(score) | {
            "score_minus_full": compare_methods(score - full_score),
            "n_by_setting_seed_method": sample[0].sum(axis=(0, 4)).tolist(),
        }
    pieces = {"soft": slice(0, 7), "middle": slice(7, 22), "tail": slice(22, 37)}
    additive = {name: compare_methods(full_terms[..., indexes].sum(axis=-1))
                for name, indexes in pieces.items()}
    total = two.sum(axis=1)
    hardness = total[..., 1] / total[..., 0]
    contrast = 100 * (hardness[:, 1] / hardness[:, 0] - 1)
    prior_path = ARCHIVE / "results.json"
    prior = json.loads(prior_path.read_text())
    archive_scope = prior["surface_domain"]["surfaces_5_6"]
    references = (
        (archive_scope["raw_surface_links"], "primary_plus_secondary"),
        (archive_scope["reconstructed"]["rules_tof"], "all_selected"),
        (archive_scope["reconstructed"]["dynamic_edgeconv"], "all_selected"),
    )
    for index, (old, category) in enumerate(references):
        row = old["windows"]["within_reach"]["contrast"]["90/0"]["contrast_percent"][category]
        estimate = contrast[:, :, index].mean(axis=1)
        measured = summary(estimate)
        np.testing.assert_allclose([measured["value"], measured["sd"], measured["q16"], measured["q84"]],
                                   [row[k] for k in ("value", "file_sd", "q16", "q84")],
                                   atol=1e-10, rtol=0)
    absolute = np.abs(contrast[:, :, 2].mean(axis=1) - contrast[:, :, 0].mean(axis=1))
    absolute -= np.abs(contrast[:, :, 1].mean(axis=1) - contrast[:, :, 0].mean(axis=1))
    totals = full.sum(axis=1)
    normalized = totals / totals.sum(axis=-1, keepdims=True)
    ratios = (normalized[:, 1] / normalized[:, 0]).mean(axis=1)
    return {
        "dataset": "Previously inspected SMASH Xe+Cs development data, 2.87 GeV per nucleon",
        "reference": "Unique primary and secondary MC neutrons with positive recorded 5/6 cell links",
        "methods": METHODS, "settings": list(SETTINGS), "seeds": seeds, "bootstrap_draws": len(draws),
        "by_setting": {s: {"events": int(events[tags == tag].sum()), "folds": assignments[s]}
                       for s, tag in SETTINGS.items()},
        "energy_edges_GeV": edges[3:].tolist(),
        "shape_ratio": {"value": ratios[0].tolist(), "sd": ratios[1:].std(axis=0, ddof=1).tolist()},
        "scores_mnat_per_entry": scores,
        "full_score_contributions_mnat_per_entry": additive,
        "bounded_Rn": {s: {m: summary(hardness[:, k].mean(axis=1)[:, i])
                           for i, m in enumerate(METHODS)} for k, s in enumerate(SETTINGS)},
        "bounded_C90_0_percent": compare_methods(contrast),
        "change_in_abs_bounded_C_residual_pp": summary(absolute),
        "provenance": {
            "spectrum_ledger_sha256": source_sha, "spectrum_manifest_sha256": digest(manifest_path),
            "prior_Rn_results_sha256": digest(prior_path), "policy_sha256": policy_sha,
            "protocol_sha256": digest(HERE / "protocol.md"), "reduction_sha256": digest(Path(__file__)),
        },
    }


if __name__ == "__main__":
    output = HERE / "results.json"
    output.write_text(json.dumps(reduce(), indent=2, allow_nan=False) + "\n")
