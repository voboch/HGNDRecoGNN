"""Swap the two saved energies and directions on the registered matched cohort."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
SCAN = REPORTS / "rapidity_export_20261117"
ROOT = REPORTS.parent
sys.path.insert(0, str(SCAN))
import scan
from export_smash_rapidity import candidate_momentum

COMBINATIONS = ["ToF/rules direction", "GNN/rules direction", "ToF/GNN direction", "GNN/GNN direction"]
METRICS = ["rapidity_MAE", "mean_reco_minus_MC_rapidity", "same_joint_bin_percent"]


def verify(path, expected):
    scan.arch.require(scan.sha(path) == expected, f"Checksum differs: {path}")
    return path


def migration(true_y, true_pt, reco_y, reco_pt):
    # Encode the four axes of the original accepted joint matrix.
    nbins = len(scan.EDGES) - 1
    def indices(x):
        a = np.searchsorted(scan.EDGES, x, side="right") - 1
        a[x == scan.EDGES[-1]] = nbins - 1
        scan.arch.require(np.all((a >= 0) & (a < nbins)), "Out-of-grid rapidity")
        return a
    dims = (2, 2, nbins, nbins)
    cells = np.ravel_multi_index((true_pt >= scan.PT_BREAK, reco_pt >= scan.PT_BREAK,
                                  indices(true_y), indices(reco_y)), dims)
    return np.bincount(cells, minlength=np.prod(dims)).reshape(dims)


def reduced(content_index, cid, z, n, r, keys, samples, reference):
    objects = pd.MultiIndex.from_arrays([n["Row"], n["Id"]])
    scan.arch.require(objects.is_unique, "Repeated truth key")
    rule_keys = np.column_stack((z["rules_keys"], np.zeros(len(r["rows"]), dtype=np.int64)))
    gnn_keys = z["gnn_keys"]
    isolated = []
    for edges, candidate_keys in ((r["edges"], rule_keys), (n["observed_edges"], gnn_keys)):
        truth, cluster = scan.arch.accepted.edge_indices(edges, objects, candidate_keys)
        isolated.append(scan.arch.isolation(truth, cluster, len(objects), len(candidate_keys)))
    dirs = [z["rules_direction"], z["gnn_direction"]]
    rows = []
    for i, seed in enumerate(scan.arch.SEEDS):
        here = keys[i][:, 0] == content_index
        p = objects.get_indexer(pd.MultiIndex.from_arrays(keys[i][here, 1:].T))
        scan.arch.require(np.all(p >= 0) and len(np.unique(p)) == len(p), f"Missing or repeated key in {cid}")
        candidates = [index[p] for index in isolated]
        scan.arch.require(all(np.all(a >= 0) for a in candidates), "Lost paired isolated candidate")
        s = samples[i][here]
        true_y, true_pt = s[:, 0], s[:, 1]
        e = [z["rules_energy_GeV"][candidates[0]], z[f"dynamic_seed_{seed}_energy_GeV"][candidates[1]]]
        np.testing.assert_array_equal(np.column_stack([true_y, true_pt, s[:, 2], *e]),
                                      np.column_stack([z["neutron_y_nn_cm"][p], z["neutron_pT_GeV"][p], n["Ekin"][p], s[:, 3:5]]))
        per_method = []
        for energy_index, direction_index in ((0, 0), (1, 0), (0, 1), (1, 1)):
            k = candidate_momentum(e[energy_index], dirs[direction_index][candidates[direction_index]])
            y, pt = k["y_nn_cm"], k["pT_GeV"]
            matrix = migration(true_y, true_pt, y, pt)
            if energy_index == direction_index:
                np.testing.assert_allclose(y, s[:, 5 + energy_index], atol=1e-12, rtol=0)
                np.testing.assert_array_equal(matrix, reference[i, energy_index])
            kept = matrix[0, 0].trace() + matrix[1, 1].trace()
            residual = y - true_y
            per_method.append([len(p), np.abs(residual).sum(), residual.sum(), kept])
        rows.append(per_method)
    return rows


def summary(replicas):
    center = replicas.mean(axis=1)
    out = scan.interval_fields(center)
    out["values_by_seed"] = replicas[0].tolist()
    out["between_seed_sd"] = replicas[0].std(axis=0, ddof=1).tolist()
    return out


def run(output):
    accepted = ROOT / "results/rapidity_export_20261117/s286_4525207/accepted"
    local = REPORTS / "local_response_diagnostics_20261118/results"
    joint = SCAN / "joint_results_20261118"
    prior = scan.arch.read_json(local / "assembly.json")
    kmeta = scan.arch.read_json(accepted / "acceptance.json", prior["sidecar_acceptance_sha256"])
    scan.arch.require(kmeta["state"] == "accepted", "Unaccepted sidecars")
    info = scan.arch.read_json(accepted / "summary.json", kmeta["summary_sha256"])
    entries = {r["content"]: r for r in info["files"]}
    primary = scan.arch.PRIMARY / "result"
    pmeta = scan.arch.read_json(scan.arch.PRIMARY / "acceptance.json")
    pins = scan.arch.read_json(primary / "summary.json", pmeta["summary_sha256"])
    records = {r["content"]: r for r in pins["files"]}
    jmeta = scan.arch.read_json(joint / "acceptance.json")
    js = scan.arch.read_json(joint / "joint.json", jmeta["joint_summary_sha256"])
    plan = scan.arch.read_json(SCAN / "launch.json")
    rule_tar, rule_entries = scan.export_inputs(scan.arch.BENCHMARK / "export_4502291",
        scan.arch.read_json(ROOT / plan["historical_plan"], plan["historical_plan_sha256"])["files"])
    with np.load(verify(local / "data.npz", prior["data_sha256"])) as d:
        ids, draws = d["content"], d["draws"]
        keys = [d[f"keys_{i}"] for i in range(3)]
        samples = [d[f"sample_{i}"] for i in range(3)]
    with np.load(verify(joint / "joint_counts.npz", jmeta["joint_ledger_sha256"])) as j:
        np.testing.assert_array_equal(ids, j["content"])
        np.testing.assert_array_equal(draws, j["weights"])
        ref = j["joint_migration"][:, :, :, 0]
        events = j["events"]
    scan.arch.require(len(set(ids)) == len(ids) == len(entries) and set(ids) == set(entries), "Invalid sidecar inventory")
    output_rows = []
    with tarfile.open(rule_tar, "r:") as archive:
        for i, cid in enumerate(ids):
            record = records[cid]
            e = rule_entries[cid]
            raw = archive.extractfile(e["member"]).read()
            scan.arch.require(scan.sha256(raw).hexdigest() == e["sha256"], "Rules graph mismatch")
            path = verify(accepted / cid / "kinematics.npz", entries[cid]["output_sha256"])
            npath = verify(primary / cid / "neutrons.npz", record["files"]["neutrons.npz"])
            with np.load(path) as z, np.load(npath) as n, np.load(BytesIO(raw)) as r:
                output_rows.append(reduced(i, cid, z, n, r, keys, samples, ref[i]))
    sums = np.asarray(output_rows)
    weights = np.vstack([np.ones(len(ids), dtype=np.int64), draws])
    total = np.tensordot(weights, sums, axes=1)
    replicas = total[..., 1:] / total[..., :1]
    replicas[..., 2] *= 100
    n = total[0, :, 0, 0].astype(int)
    np.testing.assert_array_equal(n, prior["sample_counts"])
    np.testing.assert_array_equal(n, np.asarray(js["scopes"]["pooled"]["common_counts_by_seed_and_cohort"])[:, 0])
    effects = {
        "energy_at_rules_direction": replicas[:, :, 1] - replicas[:, :, 0],
        "energy_at_GNN_direction": replicas[:, :, 3] - replicas[:, :, 2],
        "direction_at_ToF_energy": replicas[:, :, 2] - replicas[:, :, 0],
        "direction_at_GNN_energy": replicas[:, :, 3] - replicas[:, :, 1],
        "interaction": (replicas[:, :, 3] - replicas[:, :, 2]) - (replicas[:, :, 1] - replicas[:, :, 0]),
        "GNN_minus_rules": replicas[:, :, 3] - replicas[:, :, 0],
    }
    output.mkdir(exist_ok=False, parents=True)
    ledger = output / "per_block.npz"
    np.savez_compressed(ledger, content=ids, weights=draws, events=events, per_block_sums=sums)
    scan.arch.write_json(output / "comparison.json", {
        "events": int(events.sum()), "seeds": scan.arch.SEEDS, "counts_by_seed": n.tolist(),
        "combinations": COMBINATIONS, "metrics": METRICS, "components": summary(replicas),
        "paired_changes": {name: summary(value) for name, value in effects.items()},
        "matched_source_reconciliation": "All original joint matrices checked by block, seed and physical method; both original rapidities checked by object.",
        "bootstrap": "Equal seed mean inside each of 400 shared whole-file bootstrap draws; SD with ddof=1. Seed SD separate.",
        "ledger_fields": ["pairs", "sum_abs_y_error", "sum_y_error", "same_joint_bin_count"],
        "ledger_axes": ["block", "seed", "combination", "field"],
        "sha256": {"ledger": scan.sha(ledger), "program": scan.sha(Path(__file__)),
                   "pair_ledger": prior["data_sha256"], "sidecar_acceptance": prior["sidecar_acceptance_sha256"],
                   "primary_summary": pmeta["summary_sha256"], "prior_joint_ledger": jmeta["joint_ledger_sha256"],
                   "rule_manifest": scan.sha(scan.arch.BENCHMARK / "export_4502291/manifest.json"),
                   "kinematics_code": scan.sha(ROOT / "scripts/export_smash_rapidity.py")},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    run(parser.parse_args().output)
