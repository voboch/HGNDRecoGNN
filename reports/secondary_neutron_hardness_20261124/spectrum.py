"""Bin the accepted surface-linked MC tracks and frozen reconstructed candidates."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

import measure as ref

# 100 MeV display bins retain the 0.3, 1 and 2 GeV band edges and show
# the evolution of the composition within each band. No cuts are tuned.
EDGES = np.arange(41) / 10


def spectrum(energy, masks):
    in_range = (energy >= EDGES[0]) & (energy < EDGES[-1])
    return np.stack([np.histogram(energy[mask & in_range], EDGES)[0] for mask in masks])


def analyze(args):
    cid, events, archive, side, cuts, expected_primary = args
    ref.torch.set_num_threads(1)
    _, hits, observed, cells = ref.read_inputs(cid, events, archive, side, expected_primary)
    domain = ref.masks(cells)[0] & (cells.PDG.to_numpy() == 2112)
    tracks = ref.unique_neutrons(cells.loc[domain])
    parent = tracks.fMotherId.to_numpy()
    mc = spectrum(tracks.Ekin.to_numpy(), (parent == -1, parent >= 0, ~(parent >= -1)))

    frame, row, arm = ref._ordered(observed)
    gcluster = ref.audit.native_components(frame, time_window=ref.TIME_NS)
    times = hits.set_index(['Row', 'Instance']).fTime.loc[
        pd.MultiIndex.from_frame(frame[['Row', 'Instance']])].to_numpy()
    order = np.lexsort((frame.Instance.to_numpy(), times, gcluster))
    _, starts = np.unique(gcluster[order], return_index=True)
    heads = order[starts]
    local_ids = pd.Series(row[heads]).groupby([row[heads], arm[heads]]).cumcount()
    keys = np.column_stack((row[heads], local_ids, arm[heads]))

    rcluster, rrows, re, rkeep, _, _ = ref.reconstruct(observed[ref.audit.HITS])
    rules = ref.candidate_groups(observed, rcluster, len(re), ref.masks(observed)[0])
    graph = ref.candidate_groups(frame, gcluster, len(keys), ref.masks(frame)[0])
    rules_hist = spectrum(re, rules & rkeep)
    gnns = []
    with np.load(BytesIO(ref.rec.arch.accepted.checked(
            ref.rec.KIN / cid / 'kinematics.npz', side['output_sha256']))) as z:
        for key, expected in (
                ('gnn_keys', keys),
                ('gnn_head_instance', frame.Instance.to_numpy()[heads]),
                ('gnn_cluster_size', np.bincount(gcluster)),
                ('gnn_time_input_ns', frame.fTime.to_numpy()[heads]),
                ('rules_keys', np.column_stack((rrows, np.arange(len(rrows))))),
                ('rules_energy_GeV', re),
                ('rules_selection', rkeep)):
            np.testing.assert_array_equal(z[key], expected, err_msg=f'{cid}: {key}')
        for seed, cut in zip(ref.rec.SEEDS, cuts, strict=True):
            prefix = f'dynamic_seed_{seed}_'
            score, energy = (z[prefix + name] for name in ('score', 'energy_GeV'))
            selected = (score > cut) & (energy > .3) & (energy < 4)
            gnns.append(spectrum(energy, graph & selected))
    return mc, rules_hist, np.stack(gnns)


def main(archive, out, workers):
    _, _, respond, _, sidecars, baseline, provenance = ref.rec.pinned_inputs()
    content, events, draws = (respond[key] for key in ('content', 'events', 'draws'))
    policy = ref.rec.read(ref.rn.HIST / 'even_result/frozen_policy.json', ref.rn.POLICY_SHA)
    old_result = ref.rec.read(ref.HERE / 'results/results.json')
    old_digest = old_result['provenance']['counts_sha256']
    with np.load(BytesIO(ref.rec.arch.accepted.checked(
            ref.HERE / 'results/counts.npz', old_digest))) as old:
        for key, expected in [('content', content), ('events', events), ('draws', draws),
                              ('seeds', ref.rec.SEEDS), ('candidate_groups', ref.KINDS)]:
            np.testing.assert_array_equal(old[key], expected)
        linked, reco, tags = (old[key] for key in ('linked', 'reco', 'tags'))

    items = []
    for index, cid in enumerate(content):
        fold = sidecars[cid]['candidates']['dynamic_scores']['evaluation_fold']
        cuts = tuple(baseline[fold, int(seed)][1]['cuts']['75'] for seed in ref.rec.SEEDS)
        for seed, cut in zip(ref.rec.SEEDS, cuts, strict=True):
            ref.rec.need(cut == policy['cuts'][f'student_dynedge/{fold}/{seed}'], 'Cut changed')
        items.append((cid, int(events[index]), archive, sidecars[cid], cuts,
                      int(linked[index, 0, 0].sum())))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        mc, rules, gnn = map(np.stack, zip(*pool.map(analyze, items), strict=True))

    bands = (slice(0, 3), slice(3, 10), slice(10, 20), slice(20, 40))
    for band, bins in enumerate(bands):
        np.testing.assert_array_equal(mc[..., bins].sum(axis=-1), linked[:, 0, :, band])
        if band > 0:
            np.testing.assert_array_equal(rules[..., bins].sum(axis=-1), reco[:, 0, 0, 0, :, band])
            np.testing.assert_array_equal(gnn[..., bins].sum(axis=-1), reco[:, :, 1, 0, :, band])
    ref.rec.need(not (mc[:, 2].any() or rules[:, 4].any() or gnn[:, :, 4].any()),
                 'Unexpected unresolved parent in the plotted domain')
    ref.rec.need(not (rules[..., :3].any() or gnn[..., :3].any()), 'Candidates below the energy cut')

    out.mkdir(parents=True, exist_ok=True)
    ledger = out / 'spectrum_counts.npz'
    np.savez_compressed(ledger, edges=EDGES, content=content, events=events, tags=tags, draws=draws,
                        seeds=ref.rec.SEEDS, mc=mc, rules=rules, gnn=gnn,
                        mc_categories=('primary', 'secondary', 'unknown_parent'),
                        reco_categories=ref.KINDS)
    ref.rec.write(out / 'spectrum_manifest.json', {
        'events': int(events.sum()), 'bootstrap_draws': len(draws), 'seeds': list(ref.rec.SEEDS),
        'truth_energy': 'MCTrack birth kinetic energy, unique neutron with positive linked cell',
        'reco_energy': 'Frozen candidate kinetic energy, strictly between 0.3 and 4 GeV',
        'surface_ids': [5, 6],
        'validation': 'Candidate keys, rules predictions and selection replayed exactly; '
                      'histograms close by event block, category and seed against accepted bands.',
        'provenance': provenance | {'policy_sha256': ref.rn.POLICY_SHA,
                                    'hardness_ledger_sha256': old_digest,
                                    'spectrum_code_sha256': ref.rec.sha(Path(__file__)),
                                    'spectrum_ledger_sha256': ref.rec.sha(ledger)},
    })


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    main(args.raw, args.output, args.workers)
