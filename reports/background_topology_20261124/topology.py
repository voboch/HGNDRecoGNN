"""Compare fixed GNN and rules+ToF by topology of the common raw neutron response."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.insert(0, str(REPORTS / 'rn_working_point_20261124'))
import compare_rules as common

rec = common.rec
from HGNDRecoGNN.scripts import audit_smash_sources as audit
from rule import reconstruct

METHODS = ('rules_tof', 'dynamic_edgeconv')
TOPOLOGY = ('one_cell', 'multicell_one_layer', 'multilayer_connected', 'multilayer_disconnected')
DEPTH = ('first_signal_layer_1_or_2', 'first_signal_layer_3_to_8')
ENERGY = ('below_0p3_GeV', '0p3_to_1_GeV', '1_to_2_GeV', '2_to_4_GeV', '4_GeV_and_above')
GROUPS = {
    'all': ('all',), 'topology': TOPOLOGY, 'depth': DEPTH,
    'topology_by_true_energy': tuple(top + '/' + energy for top in TOPOLOGY for energy in ENERGY),
}
FIELDS = ('raw_responders', 'observed_responders', 'method_preenergy_pass', 'any_link',
          'max_one_to_one', 'split_responders', 'responders_with_shared_candidate',
          'no_observed_hit', 'method_rejected', 'reco_energy_rejected', 'sharing_deficit',
          'match_min', 'match_max')


def load_raw(directory, source):
    hits = rec.arch.accepted.checked(directory / (directory.name + '_hits.csv'), source['hits'])
    links = rec.arch.accepted.checked(directory / (directory.name + '_vacs.csv'), source['vacs'])
    # Use the accepted header and field ordering even for the raw response.
    for data, columns in ((hits, audit.HITS), (links, audit.VACS)):
        header = [value.strip() for value in data.split(b'\n', 1)[0].decode().split(',') if value.strip()]
        rec.need(header == columns, f'Raw CSV schema differs in {directory}')
    return (pd.read_csv(BytesIO(hits), names=audit.HITS, skiprows=1, dtype=float),
            pd.read_csv(BytesIO(links), names=audit.VACS, skiprows=1, dtype=float))


def topology(hits, links, truth, objects, span):
    direct = links.loc[(links.PDG == 2112) & (links.fMotherId == -1) & links.Side.isin((5, 6)),
                       ['Row', 'Instance', 'Id']]
    # The legacy table retains one resolved entrance-link record per exported cell.
    raw = hits.loc[(hits.Row < span) & (hits.fELoss > 0),
                   ['Row', 'Instance', 'DetectorId', 'LayerId', 'RowId', 'ColumnId']]
    raw = raw.merge(direct, on=['Row', 'Instance'], validate='one_to_one')
    ids = objects.get_indexer(pd.MultiIndex.from_frame(raw[['Row', 'Id']]))
    rec.need((ids >= 0).all(), 'Raw response outside accepted primary inventory')
    n = len(objects)
    groups = {key: np.full(n, -1, dtype=int) for key in GROUPS}
    from_raw = np.bincount(ids, minlength=n) > 0
    np.testing.assert_array_equal(from_raw, truth['raw_hit'] & (truth['Row'] < span))
    if not len(ids):
        return groups
    lattice = raw[['DetectorId', 'LayerId', 'RowId', 'ColumnId']].to_numpy()
    rec.need(np.array_equal(lattice, lattice.astype(int))
             and ((lattice >= 1) & (lattice <= [2, 8, 11, 11])).all(), 'Unrecognised geometry')
    unique = np.unique(np.column_stack((ids, lattice.astype(int))), axis=0)
    o, arm, layer = unique[:, :3].T
    counts = np.bincount(o, minlength=n)
    layers = np.bincount(np.unique(unique[:, :3], axis=0)[:, 0], minlength=n)
    first_layer = np.full(n, 9, dtype=int)
    np.minimum.at(first_layer, o, layer)
    # Face, edge or corner adjacency in each physical arm. The added dimension
    # keeps different neutron responses and arms disconnected.
    xyz = np.column_stack((2 * (2 * o + arm), unique[:, 2:]))
    edges = cKDTree(xyz).query_pairs(r=1, p=np.inf, output_type='ndarray')
    graph = csr_matrix((np.ones(len(edges), bool), edges.T), shape=(len(xyz), len(xyz)))
    n_components, component = connected_components(graph, directed=False)
    leaders = np.full(n_components, n, dtype=int)
    np.minimum.at(leaders, component, o)
    n_comps = np.bincount(leaders, minlength=n)
    # Distinct depth planes within each arm. Include physical arm in the
    # layer identity so responses in two arms remain spatially separated.
    top = np.where(counts == 1, 0, np.where(layers == 1, 1, np.where(n_comps == 1, 2, 3)))
    energy = np.searchsorted((.3, 1., 2., 4.), truth['Ekin'], side='right')
    groups['all'][from_raw] = 0
    groups['topology'][from_raw] = top[from_raw]
    groups['depth'][from_raw] = (first_layer[from_raw] > 2)
    groups['topology_by_true_energy'][from_raw] = top[from_raw] * len(ENERGY) + energy[from_raw]
    return groups


def matching_mask(edges, selected, n_responders, selected_candidate_count):
    obj, cl = edges
    use = selected[cl]
    src, dest = obj[use], cl[use]
    matrix = csr_matrix((np.ones(len(src), np.int8), (src, dest)),
                        shape=(n_responders, selected_candidate_count))
    return maximum_bipartite_matching(matrix, perm_type='column') >= 0


def count_method(graph, rows, candidate_rows, observed, preenergy, selected, groups):
    obj, cl = graph
    n = len(rows)
    np.testing.assert_array_equal(rows[obj], candidate_rows[cl])
    np.testing.assert_array_equal(np.bincount(obj, minlength=n) > 0, observed)
    if (groups['all'][obj] < 0).any() or (selected & ~preenergy).any():
        raise ValueError('Selection or raw response stage is inconsistent')
    passed = np.bincount(obj[preenergy[cl]], minlength=n) > 0
    active = selected[cl]
    chosen_objects, chosen_candidates = obj[active], cl[active]
    degree = np.bincount(chosen_objects, minlength=n)
    candidate_degree = np.bincount(chosen_candidates, minlength=len(selected))
    shared = np.bincount(chosen_objects[candidate_degree[chosen_candidates] > 1], minlength=n) > 0
    unique_source = np.bincount(
        obj[active & (np.bincount(cl, minlength=len(selected))[cl] == 1)], minlength=n) > 0
    # All links stay inside an event, so this gives each event its global maximum.
    assigned = matching_mask(graph, selected, n, len(selected))
    full_rank = int(assigned.sum())
    any_link = degree > 0
    recovered = np.column_stack((np.ones(n, bool), observed, passed, any_link, assigned,
                                 degree > 1, shared, ~observed, observed & ~passed,
                                 passed & ~any_link, any_link & ~assigned))
    out = {}
    for axis, category_names in GROUPS.items():
        values = groups[axis]
        count = np.zeros((len(category_names), len(FIELDS)), dtype=np.int64)
        np.add.at(count[:, :-2], values[values >= 0], recovered[values >= 0])
        # For subset S the exact range of assignments among global maxima is
        # [rank(V) - rank(V\S), rank(S)]. Independent subsets of a bipartite
        # matching extend to a max-cardinality basis of its transversal matroid.
        for i in range(len(category_names)):
            assigned_n = count[i, FIELDS.index('max_one_to_one')]
            if axis == 'all' or (not (shared & (values == i)).any()):
                lower = upper = assigned_n
            else:
                subset = values[chosen_objects] == i
                if subset.all() or not subset.any():
                    lower = upper = assigned_n
                else:
                    ranks = []
                    for mask in (subset, ~subset):
                        subgraph = csr_matrix(
                            (np.ones(mask.sum(), bool), (chosen_objects[mask], chosen_candidates[mask])),
                            shape=(n, len(selected)))
                        ranks.append(int((maximum_bipartite_matching(subgraph, perm_type='column') >= 0).sum()))
                    upper, lower = ranks[0], full_rank - ranks[1]
            count[i, -2:] = lower, upper
            rec.need(lower <= assigned_n <= upper, 'Maximum-assignment envelope')
        np.testing.assert_array_equal(count[:, 0] - count[:, 4], count[:, 7:11].sum(axis=1))
        out[axis] = count
    for key in out:
        np.testing.assert_array_equal(out[key][:, :-2].sum(axis=0), out['all'][0, :-2])
    extra = [int(unique_source.sum()), int(np.count_nonzero(candidate_degree > 1))]
    return out, extra


def count_member(cid, raw_dir, sources, primary, kin, rule, cuts, fold, span):
    row, track = primary['Row'], primary['Id']
    raw = primary['raw_hit'] & (row < span)
    observed = primary['observed_hit'] & (row < span)
    identity = pd.MultiIndex.from_arrays([row, track])
    rec.need(identity.is_unique, 'Repeated neutron identity')
    hits, links = load_raw(raw_dir, sources)
    groups = topology(hits, links, primary, identity, span)
    _, kept, _ = audit.observe(hits, links, cid.removeprefix(cid.split('/')[0] + '/') + '_hits.csv')
    cluster, rule_rows, rule_energy, rule_selection, literal, rejections = reconstruct(kept)
    for key, value in [('rows', rule_rows), ('energy', rule_energy), ('selected', rule_selection),
                       ('literal', literal), ('rule_rejections', rejections)]:
        np.testing.assert_array_equal(rule[key], value)
    np.testing.assert_array_equal(kin['rules_selection'], rule_selection)
    np.testing.assert_array_equal(kin['rules_energy_GeV'], rule_energy)
    front = np.zeros(len(rule_rows), dtype=bool)
    np.logical_or.at(front, cluster, kept.LayerId.to_numpy() <= 2)
    rule_preenergy = ~front & (np.bincount(cluster, minlength=len(rule_rows)) >= 2) & np.isfinite(rule_energy)
    np.testing.assert_array_equal(rule_selection, rule_preenergy & (rule_energy > .3) & (rule_energy < 4))
    gnn_keys = np.column_stack([primary['cluster_row'], primary['cluster_local_id'], primary['cluster_side']])
    np.testing.assert_array_equal(gnn_keys, kin['gnn_keys'])
    for column in ('Row', 'Id', 'Ekin'):
        np.testing.assert_array_equal(kin['neutron_' + column], primary[column])
    edge_reader = rec.arch.accepted.edge_indices
    rule_graph = edge_reader(rule['edges'], identity, kin['rules_keys'])
    gnn_graph = edge_reader(primary['observed_edges'], identity, gnn_keys)
    rules, rule_extra = count_method(rule_graph, row, rule_rows, observed, rule_preenergy, rule_selection, groups)
    results, extras = [], []
    for seed in rec.SEEDS:
        prefix = f'dynamic_seed_{seed}_'
        score = kin[prefix + 'score']
        energy = kin[prefix + 'energy_GeV']
        score_pass = score > cuts[f'{fold}/{seed}']
        selected = score_pass & (energy > .3) & (energy < 4)
        gnn, gnn_extra = count_method(gnn_graph, row, gnn_keys[:, 0], observed, score_pass, selected, groups)
        results.append({k: np.stack((rules[k], gnn[k])) for k in GROUPS})
        extras.append([rule_extra, gnn_extra])
    counts = {k: np.stack([s[k] for s in results]) for k in GROUPS}
    np.testing.assert_array_equal(counts['all'][:, :, 0, 0], np.full((len(rec.SEEDS), 2), raw.sum()))
    return counts, np.asarray(extras)


def dimensions(block, weights, names):
    total = np.tensordot(weights, block, axes=1)
    ratios = np.full(total.shape[:-1] + (len(FIELDS) - 1,), np.nan)
    np.divide(100 * total[..., 1:], total[..., :1], out=ratios, where=total[..., :1] > 0)
    means = ratios.mean(axis=1)
    delta = means[:, 1] - means[:, 0]
    summary = {}
    for i, category in enumerate(names):
        result = {'counts_by_seed_method_field': total[0, :, :, i].astype(int).tolist(), 'rates': {}}
        for j, field in enumerate(FIELDS[1:]):
            values = means[:, :, i, j]
            paired = delta[:, i, j]
            finite = np.isfinite(paired[1:])
            if not np.isfinite(paired[0]):
                continue
            result['rates'][field] = {
                'percent_rules_gnn': values[0].tolist(),
                'delta_pp': float(paired[0]),
                'paired_file_sd_pp': float(paired[1:].std(ddof=1)) if finite.all() and len(finite) else None,
                'paired_q16_q84_pp': np.quantile(paired[1:], [.16, .84]).tolist() if finite.all() and len(finite) else None,
                'paired_delta_by_seed_pp': (ratios[0, :, 1, i, j] - ratios[0, :, 0, i, j]).tolist(),
                'invalid_draws': int((~finite).sum()),
            }
        summary[category] = result
    return summary


def compute(raw_root, output, pilot):
    _, _, response, records, sides, baseline, provenance = rec.pinned_inputs()
    sources = {cid: rec.read(rec.KIN / cid / 'receipt.json')['source_sha256'] for cid in records}
    launch = rec.read(REPORTS / 'rapidity_export_20261117/launch.json')
    oldplan = rec.read(rec.ROOT / launch['historical_plan'], launch['historical_plan_sha256'])['files']
    tarpath, entries = common.scan.export_inputs(rec.arch.BENCHMARK / 'export_4502291', oldplan)
    original = rec.read(REPORTS / 'rn_working_point_20261124/physics75.json')
    policy = rec.read(common.rn.HIST / 'even_result/frozen_policy.json', common.rn.POLICY_SHA)
    cuts = {f'{f}/{s}': v['cuts']['75'] for (f, s), (_, v) in baseline.items()}
    rec.need(original['cuts'] == cuts and
             all(policy['cuts']['student_dynedge/' + k] == v for k, v in cuts.items()), 'Frozen cuts differ')
    content, events, draws = (response[k] for k in ('content', 'events', 'draws'))
    if pilot:
        use = content == 'bigSpot/10943245/0001'
        content, events, draws = content[use], events[use], np.empty((0, use.sum()), dtype=np.int64)
    blocks, extras = [], []
    with tarfile.open(tarpath) as tar:
        for i, cid in enumerate(content):
            side, record, entry = sides[cid], records[cid], entries[cid]
            span = int(events[i])
            rec.need(span == record['processed_span'], 'Accepted event span changed')
            # The receipt fields bind the raw cell data; compare with the
            # independently accepted historical first-hit plan as well.
            old = next(r for r in oldplan if r['content'] == cid)
            rec.need(all(sources[cid][k] == old['sha256'][k] for k in ('hits', 'vacs')), 'Raw source binding')
            rule_bytes = tar.extractfile(entry['member']).read()
            rec.need(common.sha256(rule_bytes).hexdigest() == entry['sha256'], 'Changed rules member')
            with np.load(BytesIO(rec.arch.accepted.checked(rec.KIN/cid/'kinematics.npz', side['output_sha256']))) as kin,                  np.load(BytesIO(rec.arch.accepted.checked(rec.arch.PRIMARY/'result'/cid/'neutrons.npz',
                                                            record['files']['neutrons.npz']))) as primary,                  np.load(BytesIO(rule_bytes)) as rules:
                block, extra = count_member(cid, raw_root / cid, sources[cid], primary, kin, rules, cuts,
                                            side['candidates']['dynamic_scores']['evaluation_fold'], span)
            blocks.append(block)
            extras.append(extra)
            if (i + 1) % 25 == 0:
                print(f'{i + 1}/{len(content)} development blocks', flush=True)
    counts = {k: np.stack([r[k] for r in blocks]) for k in GROUPS}
    counts_extra = np.stack(extras)
    weights = np.vstack((np.ones(len(content), dtype=int), draws))
    mass = counts['all'].sum(axis=0)[:, :, 0]
    if not pilot:
        previous = np.asarray(original['responders']['counts_by_seed_method_field'])
        rebound = np.stack([mass[..., 0], mass[..., 1], counts_extra.sum(axis=0)[..., 0],
                            mass[..., 4], mass[..., 3]], axis=-1)
        np.testing.assert_array_equal(previous, rebound)
    output.mkdir(parents=True, exist_ok=False)
    ledger = output / 'topology_blocks.npz'
    np.savez_compressed(ledger, content=content, events=events, draws=draws, extra_counts=counts_extra,
                        extra_fields=['unique_source_covered', 'merged_candidates'],
                        seeds=rec.SEEDS, methods=METHODS, fields=FIELDS, **counts)
    report = {
        'scope': 'pilot' if pilot else 'development',
        'events': int(events.sum()), 'source_blocks': len(content),
        'cut_policy_sha256': common.rn.POLICY_SHA, 'score_cuts': cuts,
        'reco_energy_window_GeV_exclusive': [.3, 4.], 'methods': METHODS,
        'seeds': rec.SEEDS, 'count_fields': FIELDS, 'bootstrap_draws': len(draws),
        'closure_physics75_counts': not pilot,
        'summary': {k: dimensions(counts[k], weights, names) for k, names in GROUPS.items()},
        'selected_merged_candidates_by_seed_method': counts_extra.sum(axis=0)[..., 1].tolist(),
        'provenance': provenance | {'paired_reference_sha256': rec.sha(REPORTS / 'rn_working_point_20261124/physics75.json'),
                                    'rules_archive_sha256': rec.sha(tarpath),
                                    'raw_source_manifest_sha256': launch['historical_plan_sha256'],
                                    'reducer_sha256': rec.sha(Path(__file__)),
                                    'block_counts_sha256': rec.sha(ledger)},
    }
    rec.write(output / 'topology.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    compute(args.raw_root, args.output, args.pilot)
