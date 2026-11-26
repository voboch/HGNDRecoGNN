"""Resolve the non-neutron candidate spectrum using accepted hits and scores."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

import composition as ref

HERE = Path(__file__).resolve().parent
SPECTRUM = HERE.parent / "secondary_neutron_hardness_20261124/results/spectrum_counts.npz"
BANDS = (("0.3–1", .3, 1.), ("1–2", 1., 2.), ("2–4", 2., 4.), ("0.3–4", .3, 4.))
GROUPS = (*ref.SPECIES[1:], "multiple_non_neutron_groups")


def classify(frame, components, size):
    labels, _, _, _ = ref.domains(frame, components, size)
    inventory = labels[ref.DOMAINS.index("all_saved_surfaces")]
    category = ref.PARTITION.index("other_particles_only")
    other_only = inventory[category]
    present = inventory[len(ref.PARTITION):len(ref.PARTITION) + len(ref.SPECIES)]
    multiplicity = present[1:].sum(axis=0)
    exclusive = np.vstack((present[1:] & (multiplicity == 1), multiplicity > 1)) & other_only
    np.testing.assert_array_equal(exclusive.sum(axis=0), other_only)
    return np.vstack((np.ones(size, dtype=bool), present, exclusive))


def histogram(energy, selected, categories, edges):
    return np.stack([np.histogram(energy[selected & mask], edges)[0] for mask in categories])


def analyze(item):
    cid, span, raw, sidecar, cuts, edges = item
    ref.torch.set_num_threads(1)
    part = cid.split("/")[-1]
    paths = [raw / cid / f"{part}_{kind}.csv" for kind in ("hits", "vacs")]
    for path, kind in zip(paths, ("hits", "vacs"), strict=True):
        ref.rec.need(ref.rec.sha(path) == sidecar["source_sha256"][kind], f"{cid}: {kind} SHA")
    hits = ref.audit.read_csv(paths[0], ref.audit.HITS)
    links = ref.audit.read_csv(paths[1], ref.audit.VACS)
    _, obs, rejected = ref.audit.observe(hits, links, "/".join(cid.split("/")[1:]) + "_hits.csv")
    ref.rec.need(rejected == 0 and obs.Row.max() < span, f"{cid}: observation population")

    frame, rows, arms = ref._ordered(obs)
    components = ref.audit.native_components(frame, time_window=ref.TIME_NS)
    times = hits.set_index(["Row", "Instance"]).fTime.loc[
        pd.MultiIndex.from_frame(frame[["Row", "Instance"]])].to_numpy()
    order = np.lexsort((frame.Instance.to_numpy(), times, components))
    _, starts = np.unique(components[order], return_index=True)
    heads = order[starts]
    local_ids = pd.Series(rows[heads]).groupby([rows[heads], arms[heads]]).cumcount()
    keys = np.column_stack((rows[heads], local_ids, arms[heads]))
    r_components, r_rows, r_energy, r_selected, _, _ = ref.reconstruct(obs[ref.audit.HITS])
    r_categories = classify(obs, r_components, len(r_energy))
    g_categories = classify(frame, components, len(keys))
    rules = histogram(r_energy, r_selected, r_categories, edges)
    payload = ref.rec.arch.accepted.checked(ref.rec.KIN / cid / "kinematics.npz",
                                            sidecar["output_sha256"])
    pairs = []
    with np.load(BytesIO(payload)) as saved:
        for name, expected in (
            ("gnn_keys", keys),
            ("gnn_head_instance", frame.Instance.to_numpy()[heads]),
            ("gnn_cluster_size", np.bincount(components)),
            ("gnn_time_input_ns", frame.fTime.to_numpy()[heads]),
            ("rules_keys", np.column_stack((r_rows, np.arange(len(r_rows))))),
            ("rules_energy_GeV", r_energy),
            ("rules_selection", r_selected),
        ):
            np.testing.assert_array_equal(saved[name], expected, err_msg=f"{cid}: {name}")
        for seed, cut in zip(ref.rec.SEEDS, cuts, strict=True):
            prefix = f"dynamic_seed_{seed}_"
            energy, score = (saved[prefix + key] for key in ("energy_GeV", "score"))
            use = (score > cut) & (energy > .3) & (energy < 4.)
            pairs.append((rules, histogram(energy, use, g_categories, edges)))
    return np.asarray(pairs)


def reference_inputs():
    comp_path = HERE / "composition_results.npz"
    comp_meta = ref.rec.read(comp_path.with_suffix(".json"))
    spec_meta = ref.rec.read(SPECTRUM.with_name("spectrum_manifest.json"))
    policy_sha = comp_meta["provenance"]["frozen_policy_sha256"]
    ref.rec.need(policy_sha == spec_meta["provenance"]["policy_sha256"], "Frozen policies differ")
    comp_sha = comp_meta["provenance"]["counts_ledger_sha256"]
    spec_sha = spec_meta["provenance"]["spectrum_ledger_sha256"]
    with (
        np.load(BytesIO(ref.rec.arch.accepted.checked(comp_path, comp_sha))) as comp,
        np.load(BytesIO(ref.rec.arch.accepted.checked(SPECTRUM, spec_sha))) as spec,
    ):
        for left, right in (("content", "content"), ("events", "events"),
                            ("draws", "draws"), ("seed", "seeds")):
            np.testing.assert_array_equal(comp[left], spec[right])
        np.testing.assert_array_equal(comp["method"], ref.METHODS)
        np.testing.assert_array_equal(comp["windows"], ref.WINDOWS)
        np.testing.assert_array_equal(comp["domains"], ref.DOMAINS)
        start = np.searchsorted(spec["edges"], .3)
        edges = spec["edges"][start:]
        gnn = spec["gnn"].sum(axis=2)
        rules = np.broadcast_to(spec["rules"].sum(axis=1)[:, None, :], gnn.shape)
        totals = np.stack((rules, gnn), axis=2)[..., start:]
        windows = comp["composition"][:, :, :, 1:, ref.DOMAINS.index("all_saved_surfaces"), :]
        return (comp["content"], comp["events"], comp["draws"], edges, totals, windows,
                {"frozen_policy_sha256": policy_sha, "composition_ledger_sha256": comp_sha,
                 "candidate_spectrum_ledger_sha256": spec_sha})


def rates(samples):
    central = samples[0]
    change = samples[:, 1] - samples[:, 0]
    sd = change[1:].std(axis=0, ddof=1)
    return {
        "rules": central[0].tolist(), "gnn": central[1].tolist(),
        "gnn_minus_rules": change[0].tolist(), "paired_sd": sd.tolist(),
    }


def run(raw, output, workers):
    content, events, draws, edges, totals, windows, references = reference_inputs()
    _, _, respond, _, sidecars, baseline, provenance = ref.rec.pinned_inputs()
    for key, expected in (("content", content), ("events", events), ("draws", draws)):
        np.testing.assert_array_equal(respond[key], expected)
    policy = ref.rec.read(ref.rn.HIST / "even_result/frozen_policy.json",
                          references["frozen_policy_sha256"])
    ref.rec.need(policy["selected_targets"][ref.rn.BASELINE] == "75", "Frozen working point")
    tasks = []
    for cid, span in zip(content, events, strict=True):
        sidecar = sidecars[cid]
        fold = sidecar["candidates"]["dynamic_scores"]["evaluation_fold"]
        cuts = tuple(baseline[fold, int(seed)][1]["cuts"]["75"] for seed in ref.rec.SEEDS)
        for seed, cut in zip(ref.rec.SEEDS, cuts, strict=True):
            ref.rec.need(cut == policy["cuts"][f"{ref.rn.BASELINE}/{fold}/{seed}"], "Cut changed")
        tasks.append((cid, int(span), raw, sidecar, cuts, edges))

    file_counts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(analyze, tasks):
            file_counts.append(result)
            if len(file_counts) % 48 == 0:
                print(f"Replayed {len(file_counts)}/{len(tasks)} event groups", flush=True)

    values = np.stack(file_counts)
    np.testing.assert_array_equal(values[..., 0, :], totals)
    any_stop = 1 + len(ref.SPECIES)
    counts = values[..., any_stop:, :]
    col = 1 + ref.PARTITION.index("other_particles_only")
    for index, (_, lo, hi) in enumerate((BANDS[3], BANDS[0], BANDS[2])):
        mask = (edges[:-1] >= lo) & (edges[1:] <= hi)
        binned = values[..., mask].sum(axis=-1)
        np.testing.assert_array_equal(binned[..., 0], windows[..., index, 0])
        np.testing.assert_array_equal(binned[..., 1:any_stop],
                                      windows[..., index, 1 + len(ref.PARTITION):
                                              1 + len(ref.PARTITION) + len(ref.SPECIES)])
        np.testing.assert_array_equal(binned[..., any_stop:].sum(axis=-1), windows[..., index, col])

    weights = np.vstack((np.ones(len(events), dtype=int), draws))
    per_thousand = 1_000 * np.tensordot(weights, counts.mean(axis=1), axes=1)
    per_thousand /= (weights @ events)[:, None, None, None]
    by_band = {}
    for name, lo, hi in BANDS:
        mask = (edges[:-1] >= lo) & (edges[1:] <= hi)
        selected = per_thousand[..., mask].sum(axis=-1)
        by_band[name] = {"groups": rates(selected), "total": rates(selected.sum(axis=-1))}
    ledger = output.with_suffix(".npz")
    if ledger.exists() or output.exists():
        raise FileExistsError(f"Use a new output path for {output}")
    np.savez_compressed(ledger, content=content, events=events, draws=draws, edges=edges,
                        seeds=ref.rec.SEEDS, methods=ref.METHODS, groups=GROUPS, counts=counts)
    ref.rec.write(output, {
        "events": int(events.sum()), "draws": len(draws), "methods": ref.METHODS, "groups": GROUPS,
        "energy_edges_GeV": edges.tolist(),
        "scope": "Candidates with at least one resolved non-neutron link and no resolved neutron link across all saved surfaces. Groups partition candidates by the resolved non-neutron particle groups present.",
        "units": "Candidates per 1,000 processed events per GeV for the spectrum and per 1,000 processed events for bands",
        "spectrum": rates(per_thousand / np.diff(edges)),
        "bands": by_band,
        "provenance": provenance | references | {"counts_ledger_sha256": ref.rec.sha(ledger),
                                                  "reduction_sha256": ref.rec.sha(Path(__file__))},
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    run(args.raw, args.output, args.workers)
