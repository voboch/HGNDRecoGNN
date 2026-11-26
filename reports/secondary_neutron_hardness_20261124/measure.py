"""Paired hardness in the archived HGND surface-link sample and frozen candidates."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'background_topology_20261124'))
from composition import audit, rec, rn, reconstruct, torch, _ordered, TIME_NS

KINDS = ('primary', 'secondary', 'mixed', 'no_neutron', 'unknown_parent')
BANDS = ('below_soft', 'soft', 'between', 'hard_2_to_4', 'above_4', 'missing_energy')
DOMAINS = ('surfaces_5_6', 'all_saved_surfaces')
METHODS = ('rules_tof', 'dynamic_edgeconv')
PAIRS = (('90', '0'), ('18', '0'), ('90', '18'))


def bands(energy, selected, inclusive=False):
    above_floor = energy >= .3 if inclusive else energy > .3
    return (selected & ~above_floor & np.isfinite(energy),
            selected & above_floor & (energy < 1),
            selected & (energy >= 1) & (energy < 2),
            selected & (energy >= 2) & (energy < 4),
            selected & (energy >= 4),
            selected & ~np.isfinite(energy))


def masks(frame):
    known = (frame.Id.to_numpy() >= 0) & (frame.Side.to_numpy() > 0)
    return (known & frame.Side.isin([5, 6]).to_numpy(), known)


def unique_neutrons(frame):
    frame = frame[['Row', 'Id', 'Ekin', 'fMotherId']].drop_duplicates()
    rec.need(not frame.duplicated(['Row', 'Id']).any(), 'One track has conflicting energy or parent')
    return frame


def track_counts(frame):
    frame = unique_neutrons(frame)
    e, parent = frame.Ekin.to_numpy(), frame.fMotherId.to_numpy()
    cols = bands(e, np.ones(len(e), bool), inclusive=True)
    return np.array([[int((flag & mask).sum()) for mask in cols]
                     for flag in (parent == -1, parent >= 0, ~(parent >= -1))])


def candidate_groups(frame, cluster, n, domain):
    pdg = frame.PDG.to_numpy()
    mom = frame.fMotherId.to_numpy()
    neut = domain & (pdg == 2112)
    def has(mask):
        return np.bincount(cluster[mask], minlength=n) > 0
    primary = has(neut & (mom == -1))
    secondary = has(neut & (mom >= 0))
    unknown = has(neut & ~(mom >= -1))
    summary = np.stack((primary & ~secondary & ~unknown, secondary & ~primary & ~unknown,
                        primary & secondary & ~unknown, ~(primary | secondary | unknown), unknown))
    np.testing.assert_array_equal(summary.sum(axis=0), np.ones(n, dtype=int))
    return summary


def candidate_counts(group, energy, selected):
    return np.array([[(group_mask & band).sum() for band in bands(energy, selected)]
                     for group_mask in group], dtype=np.int64)


def read_inputs(cid, span, archive, side, expected_primary):
    folder = archive / cid
    raw_files = [folder / f'{folder.name}_{name}.csv' for name in ('hits', 'vacs')]
    for path, key in zip(raw_files, ('hits', 'vacs'), strict=True):
        rec.need(rec.sha(path) == side['source_sha256'][key], f'{cid}: {key} digest change')
    hits = audit.read_csv(raw_files[0], audit.HITS)
    links = audit.read_csv(raw_files[1], audit.VACS)
    raw = hits.loc[(hits.Row < span) & (hits.fELoss > 0), ['Row', 'Instance']]
    cells = raw.merge(links, on=['Row', 'Instance'], how='inner', validate='one_to_one')
    rec.need(len(cells) == len(raw), f'{cid}: missing raw links')
    counts = np.stack([track_counts(cells.loc[domain & (cells.PDG == 2112)])
                       for domain in masks(cells)])
    rec.need(counts[0, 0].sum() == expected_primary, f'{cid}: primary responder count')
    _, observed, rejected = audit.observe(hits, links, f'{cid.split("/", 1)[1]}_hits.csv')
    rec.need(rejected == 0 and (observed.Row < span).all(), f'{cid}: observation population')
    return counts, hits, observed, cells


def analyze(args):
    cid, span, archive, side, cuts, accepted, expected_primary = args
    torch.set_num_threads(1)
    linked, hits, observed, cells = read_inputs(cid, span, archive, side, expected_primary)
    frame, row, arm = _ordered(observed)
    gcluster = audit.native_components(frame, time_window=TIME_NS)
    times = hits.set_index(['Row', 'Instance']).fTime.loc[
        pd.MultiIndex.from_frame(frame[['Row', 'Instance']])].to_numpy()
    order = np.lexsort((frame.Instance.to_numpy(), times, gcluster))
    _, starts = np.unique(gcluster[order], return_index=True)
    heads = order[starts]
    local_ids = pd.Series(row[heads]).groupby([row[heads], arm[heads]]).cumcount()
    keys = np.column_stack((row[heads], local_ids, arm[heads]))
    rcluster, rrows, re, rkeep, _, _ = reconstruct(observed[audit.HITS])
    front = np.zeros(len(re), bool)
    np.logical_or.at(front, rcluster, observed.LayerId.to_numpy() <= 2)
    rpass = ~front & (np.bincount(rcluster, minlength=len(re)) >= 2) & np.isfinite(re)
    np.testing.assert_array_equal(rkeep, rpass & (re > .3) & (re < 4))
    domains = (masks(observed), masks(frame))
    labels = tuple([candidate_groups(table, cl, n, m) for m in ms]
                   for table, cl, n, ms in zip((observed, frame), (rcluster, gcluster),
                                               (len(re), len(keys)), domains, strict=True))
    cand, tracks, perf, discriminants = [], [], [], []
    raw_neutron = (cells.PDG == 2112).to_numpy()
    with np.load(BytesIO(rec.arch.accepted.checked(
            rec.KIN / cid / 'kinematics.npz', side['output_sha256']))) as z:
        for k, value in [('gnn_keys', keys), ('gnn_head_instance', frame.Instance.to_numpy()[heads]),
                         ('gnn_cluster_size', np.bincount(gcluster)),
                         ('gnn_time_input_ns', frame.fTime.to_numpy()[heads]),
                         ('rules_keys', np.column_stack((rrows, np.arange(len(rrows))))),
                         ('rules_energy_GeV', re), ('rules_selection', rkeep)]:
            np.testing.assert_array_equal(z[k], value)
        primary_index = pd.MultiIndex.from_arrays([z['neutron_Row'], z['neutron_Id']])
        csv_primary = unique_neutrons(cells.loc[masks(cells)[0] & raw_neutron & (cells.fMotherId == -1)])
        index = primary_index.get_indexer(pd.MultiIndex.from_frame(csv_primary[['Row', 'Id']]))
        rec.need((index >= 0).all(), f'{cid}: primary identity')
        np.testing.assert_allclose(csv_primary.Ekin, z['neutron_Ekin'][index], rtol=0, atol=1e-6)
        for si, seed in enumerate(rec.SEEDS):
            pre = f'dynamic_seed_{seed}_'
            scores, ge = z[pre + 'score'], z[pre + 'energy_GeV']
            gpass = scores > cuts[si]
            np.testing.assert_array_equal(rec.arch.candidate_bands(
                ge, gpass, z['gnn_native_label'].astype(bool)), accepted[si], err_msg=cid)
            gkeep = gpass & (ge > .3) & (ge < 4)
            seed_cand, seed_tracks = [], []
            for by_domain, table, cluster, energy, passed, bounded, domain_masks in zip(
                    labels, (observed, frame), (rcluster, gcluster), (re, ge),
                    (rpass, gpass), (rkeep, gkeep), domains, strict=True):
                seed_cand.append([candidate_counts(flags, energy, passed) for flags in by_domain])
                seed_tracks.append([track_counts(table.loc[m & (table.PDG == 2112)
                                                              & bounded[cluster]])
                                    for m in domain_masks])
            cand.append(seed_cand)
            tracks.append(seed_tracks)
            # Exclude any recorded non-neutron PDG or unknown neutron parent
            # across all surfaces; label purity for this comparison is at 5/6.
            other = (frame.PDG.to_numpy() != 2112) | ~(frame.fMotherId.to_numpy() >= -1)
            has_other = np.bincount(gcluster[other], minlength=len(keys)) > 0
            usable = (ge > .3) & (ge < 4) & ~has_other
            pure = labels[1][0][:2, :] & labels[1][1][:2, :] & usable
            perf.append(np.stack((pure.sum(axis=1), (pure & gpass).sum(axis=1))))
            keep = pure.any(axis=0)
            discriminants.append(np.column_stack((pure[0, keep], scores[keep], ge[keep],
                                                   z['gnn_cluster_size'][keep])))
    return linked, np.array(cand), np.array(tracks), np.array(perf), discriminants


def difference(a, b):
    return rn.stats(b - a)


def measure(data, counts, events, mixed=False):
    # Count tracks once without averaging; count candidates with the models
    # fixed, averaging the three seed-specific ratios within each draw.
    if counts.ndim == 3:
        counts = counts[:, None, ...]
    policy_counts = {'primary': counts[..., 0, :],
                     'secondary': counts[..., 1, :],
                     'primary_plus_secondary': counts[..., :2, :].sum(axis=-2)}
    if mixed:
        policy_counts['all_with_resolved_neutron_link'] = counts[..., :3, :].sum(axis=-2)
        policy_counts['all_selected'] = counts.sum(axis=-2)
    event_totals = rn.totals(data, events)
    values = {name: rn.totals(data, val) for name, val in policy_counts.items()}
    result = {'bands': BANDS, 'by_setting': {}, 'windows': {}}
    for setting, denom in event_totals.items():
        arrays = {name: v[setting] for name, v in values.items()}
        yields = {k: (v / denom[:, None, None]).mean(axis=1) for k, v in arrays.items()}
        total = {k: y.sum(axis=1) for k, y in yields.items()}
        result['by_setting'][setting] = {
            'events': int(denom[0]), 'counts_by_seed': {k: v[0].tolist() for k, v in arrays.items()},
            'yield_per_event': {k: [rn.stats(x) for x in y.T] for k,y in yields.items()},
            'total_over_all_bands_per_event': {k: rn.stats(x) for k, x in total.items()},
            'secondary_fraction_of_primary_plus_secondary_percent': rn.stats(
                rn.ratio(total['secondary'], total['primary_plus_secondary'], 100)),
            'added_secondary_only_vs_primary_pp_by_band': [
                rn.stats(v) for v in rn.ratio(yields['secondary'], yields['primary'], 100).T],
        }
    for window, indexes in (('open_upper', (3, 4)), ('within_reach', (3,))):
        hardness = {q: {s: rn.ratio(x[..., list(indexes)].sum(axis=-1), x[..., 1])
                        for s, x in setting_counts.items()} for q, setting_counts in values.items()}
        means = {q: {s: v.mean(axis=1) for s, v in hs.items()} for q, hs in hardness.items()}
        by_setting = {}
        for setting in rn.TAGS:
            base, combo = (means[k][setting] for k in ('primary', 'primary_plus_secondary'))
            by_setting[setting] = {'hardness': {q: rn.stats(h[setting]) for q, h in means.items()},
                                   'added_secondary_shift': difference(base, combo),
                                   'added_secondary_relative_change_percent': rn.stats(rn.ratio(combo, base, 100)-100)}
        by_pair = {}
        for a,b in PAIRS:
            paired = {q: (rn.ratio(h[a], h[b], 100)-100).mean(axis=1) for q,h in hardness.items()}
            by_pair[f'{a}/{b}'] = {'contrast_percent': {q: rn.stats(x) for q,x in paired.items()},
                                  'secondary_addition_shift_pp': difference(paired['primary'], paired['primary_plus_secondary'])}
            if mixed:
                by_pair[f'{a}/{b}']['mixed_addition_shift_pp'] = difference(
                    paired['primary_plus_secondary'], paired['all_with_resolved_neutron_link'])
        result['windows'][window] = {'by_setting': by_setting, 'contrast': by_pair}
    return result


def separation(perf, features, draws, ledger):
    weights = np.vstack([np.ones(draws.shape[1], dtype=int), draws])
    counts = np.tensordot(weights, perf, axes=1)
    retention = rn.ratio(counts[..., 1, :], counts[..., 0, :], 100).mean(axis=1)
    rates, histogram = [], {}
    for seed, data in zip(rec.SEEDS, features, strict=True):
        target = data[:, 0].astype(bool)
        values, inverse = np.unique(data[:, 1], return_inverse=True)
        histogram[f'values_{seed}'] = values
        histogram[f'primary_{seed}'] = np.bincount(inverse[target], minlength=len(values))
        histogram[f'secondary_{seed}'] = np.bincount(inverse[~target], minlength=len(values))
        rates.append({'seed': int(seed), 'primary_candidates': int(target.sum()),
                      'secondary_candidates': int((~target).sum()), 'primary_fraction': target.mean(),
                      'score_auc': roc_auc_score(target, data[:, 1]),
                      'score_average_precision': average_precision_score(target, data[:, 1]),
                      'reco_energy_auc_high_is_primary': roc_auc_score(target, data[:, 2]),
                      'num_cells_auc_high_is_primary': roc_auc_score(target, data[:, 3])})
    np.savez_compressed(ledger, **histogram)
    return {'per_seed': rates, 'rank_histogram_sha256': rec.sha(ledger),
            'retained_primary_percent': rn.stats(retention[:, 0]),
            'retained_secondary_percent': rn.stats(retention[:, 1]),
            'primary_minus_secondary_retention_pp': rn.stats(retention[:, 0] - retention[:, 1])}


def main(archive, output, workers):
    _, _, respond, _, sidecars, baseline, provenance = rec.pinned_inputs()
    historical = rn.historical('even')
    content, draws, events = (respond[k] for k in ('content', 'draws', 'events'))
    np.testing.assert_array_equal(historical['content'], content)
    np.testing.assert_array_equal(historical['draws'], draws)
    policy = rec.read(rn.HIST / 'even_result/frozen_policy.json', rn.POLICY_SHA)
    accepted = historical['alternative_candidate_counts'][:, :, historical['baseline_index'], rn.TARGETS.index('75')]
    topology = HERE.parent / 'background_topology_20261124'
    topology_meta = rec.read(topology / 'topology.json')
    with np.load(BytesIO(rec.arch.accepted.checked(topology / 'topology_blocks.npz',
                                                   topology_meta['provenance']['block_counts_sha256']))) as topo:
        np.testing.assert_array_equal(topo['content'], content)
        primary = topo['all'][:, 0, 0, 0, 0].copy()
    items = []
    for i, cid in enumerate(content):
        fold = sidecars[cid]['candidates']['dynamic_scores']['evaluation_fold']
        cuts = tuple(baseline[fold, int(s)][1]['cuts']['75'] for s in rec.SEEDS)
        for seed, cut in zip(rec.SEEDS, cuts, strict=True):
            rec.need(cut == policy['cuts'][f'student_dynedge/{fold}/{seed}'], 'Cut changed')
        items.append((cid, int(events[i]), archive, sidecars[cid], cuts, accepted[i], primary[i]))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(analyze, items):
            results.append(row)
            if len(results) % 48 == 0:
                print(len(results), len(items), flush=True)
    linked, reco, selected_tracks, perf, feature = zip(*results, strict=True)
    linked, reco, selected_tracks, perf = map(np.asarray, (linked, reco, selected_tracks, perf))
    # Reconstructed rule and GNN hard/soft totals close on the accepted
    # working-point output. Each reconstructed category is disjoint.
    ref_path = HERE.parent / 'rn_working_point_20261124/physics75.json'
    wy = reco[..., 0, :, :].sum(axis=-2)
    gnn_bands = wy[:, :, 1][:, :, [1, 3, 4]]
    np.testing.assert_array_equal(gnn_bands, accepted[..., :3])
    rule_total = int(wy[:, 0, 0, 1:4].sum())
    gnn_total = wy[:, :, 1, 1:4].sum(axis=(0, 2))
    composition = rec.read(topology / 'composition_results.json')
    comp = composition['domains']['all_saved_surfaces']['reconstructed_0p3_to_4']['candidate_count_by_seed']
    np.testing.assert_array_equal(comp['rules'], [rule_total] * len(rec.SEEDS))
    np.testing.assert_array_equal(comp['gnn'], gnn_total)
    features = [np.concatenate(column) for column in zip(*feature, strict=True)]
    output.mkdir(parents=True, exist_ok=False)
    ledger = output / 'counts.npz'
    np.savez_compressed(ledger, content=content, tags=historical['tags'], events=events, draws=draws,
                        linked=linked, reco=reco, selected_tracks=selected_tracks, perf=perf,
                        domains=DOMAINS, methods=METHODS, candidate_groups=KINDS, bands=BANDS,
                        seeds=rec.SEEDS)
    result = {'events': int(events.sum()), 'bootstrap_draws': len(draws), 'seeds': rec.SEEDS,
              'provenance': provenance | {'policy_sha256': rn.POLICY_SHA, 'code_sha256': rec.sha(Path(__file__)),
                                          'response_75_sha256': rec.sha(ref_path), 'counts_sha256': rec.sha(ledger)},
              'closure': {'primary_responders_by_block': True, 'primary_birth_energy_vs_accepted': True,
                          'gnn_bands_by_block_seed': True, 'selected_candidate_totals_vs_composition': True},
              'energy_definitions': {'raw_surface_links': 'MCTrack kinetic energy at birth',
                                     'reconstructed': 'method energy, frozen detector-only predictions',
                                     'linked_after_reco_cut': 'birth energy of unique linked tracks with a selected candidate in 0.3<Treco<4'},
              'surface_domain': {},
              'score_separation': separation(perf, features, draws, output / 'score_ranks.npz')}
    for i, domain in enumerate(DOMAINS):
        result['surface_domain'][domain] = {
            'raw_surface_links': measure(historical, linked[:, i], events),
            'reconstructed': {m: measure(historical, reco[:, :, j, i], events, mixed=True)
                              for j, m in enumerate(METHODS)},
            'linked_after_reco_cut': {m: measure(historical, selected_tracks[:, :, j, i], events)
                                      for j, m in enumerate(METHODS)},
        }
    rec.write(output / 'results.json', result)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    rec.need(not args.output.exists(), 'Output already exists')
    main(args.raw, args.output, args.workers)
