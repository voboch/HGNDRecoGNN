"""Decompose selected isolated GNN energy errors by the rules graph and selection."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'reports/cluster_context_20261123'))
import compare_reconstruction as c

GROUPS = ('both_isolated_selected', 'rules_isolated_rejected', 'no_observed_rules_link',
          'rules_nonisolated_without_selected_link', 'rules_nonisolated_with_selected_link')
FIELDS = ('count', 'gnn_absolute_error_GeV', 'gnn_signed_error_GeV', 'rules_absolute_error_GeV')
# Inherited true-energy response bins, preserving the registered 3.5--4 GeV slice.
EDGES = tuple(e for e in c.arch.ENERGY_EDGES if e <= 4)
BINS = {'true_0p3_to_4': (.3, 4), **{f'true_{a:g}_to_{b:g}': (a, b)
                                              for a, b in zip(EDGES[:-1], EDGES[1:])}}
MAJOR = {'both_isolated_selected': [0], 'no_selected_rules_link': [1, 2, 3],
         'selected_rules_but_nonisolated_preselection': [4], 'own_selected_isolated_gnn': list(range(5))}


def statistics(values):
    mean = values.mean(axis=1)
    valid = np.isfinite(mean)
    return {'value': float(mean[0]) if valid[0] else None,
            'file_sd': float(mean[1:].std(ddof=1)) if valid.all() else None,
            'q16_q84': np.quantile(mean[1:], [.16, .84]).tolist() if valid.all() else None,
            'invalid_draws': int((~valid[1:]).sum()),
            'by_seed': [float(v) if np.isfinite(v) else None for v in values[0]],
            'between_seed_sd': float(values[0].std(ddof=1)) if np.isfinite(values[0]).all() else None}


def summarize(sums, weights):
    totals = np.tensordot(weights, sums, axes=1)
    own = totals.sum(axis=2)
    result = {}
    for bi, name in enumerate(BINS):
        rows = {}
        common_mae = c.arch.count_ratio(totals[:, :, 0, bi, 1], totals[:, :, 0, bi, 0], 1000)
        for group, indices in {**{key: [i] for i, key in enumerate(GROUPS)}, **MAJOR}.items():
            z = totals[:, :, indices, bi].sum(axis=2)
            mae = c.arch.count_ratio(z[..., 1], z[..., 0], 1000)
            share = c.arch.count_ratio(z[..., 0], own[..., bi, 0])
            contribution = c.arch.count_ratio(z[..., 1], own[..., bi, 0], 1000)
            row = {'counts_by_seed': z[0, :, 0].astype(int).tolist(), 'fraction_of_own_percent': statistics(100*share),
                   'gnn_MAE_MeV': statistics(mae),
                   'gnn_bias_MeV': statistics(c.arch.count_ratio(z[..., 2], z[..., 0], 1000)),
                   'gnn_weighted_MAE_contribution_MeV': statistics(contribution),
                   'gnn_MAE_minus_common_MeV': statistics(mae-common_mae),
                   'contribution_to_own_minus_common_MeV': statistics(contribution-share*common_mae)}
            if group == 'both_isolated_selected':
                rule_mae = c.arch.count_ratio(z[..., 3], z[..., 0], 1000)
                row['rules_MAE_MeV'] = statistics(rule_mae)
                row['paired_gnn_minus_rules_MAE_MeV'] = statistics(mae-rule_mae)
            rows[group] = row
        # Check the count- and error-weighted decomposition in every seed/draw.
        contributions = sum(c.arch.count_ratio(totals[:, :, indices, bi, 1].sum(axis=2),
                                               own[:, :, bi, 0], 1000)
                            for key, indices in MAJOR.items() if key != 'own_selected_isolated_gnn')
        direct = c.arch.count_ratio(own[:, :, bi, 1], own[:, :, bi, 0], 1000)
        np.testing.assert_allclose(contributions, direct, rtol=1e-12, atol=1e-12)
        result[name] = rows
    return result


def run(output):
    c.need(not output.exists(), 'Output must be new')
    _, _, responding, records, sidecars, _, provenance = c.pinned_inputs()
    content, draws, events = (responding[k] for k in ('content', 'draws', 'events'))
    rapid = ROOT / 'reports/rapidity_export_20261117'
    launch = c.read(rapid / 'launch.json')
    rules_plan = c.read(ROOT / launch['historical_plan'], launch['historical_plan_sha256'])
    tarpath, entries = c.responders.export_inputs(c.arch.BENCHMARK / 'export_4502291', rules_plan['files'])
    local = ROOT / 'reports/local_response_diagnostics_20261118/results'
    assembled = c.read(local / 'assembly.json')
    with np.load(BytesIO(c.arch.accepted.checked(local / 'data.npz', assembled['data_sha256']))) as z:
        np.testing.assert_array_equal(content, z['content'])
        np.testing.assert_array_equal(draws, z['draws'])
        old_keys = [z[f'keys_{si}'].copy() for si in range(3)]
    per_file, cohort_keys = [], [[] for _ in range(3)]
    with tarfile.open(tarpath, 'r:') as archive:
        for fi, cid in enumerate(content):
            record = records[cid]
            truth, gkeys, graph, _, _, _, saved = c.graph_file(record, sidecars[cid])
            geometry = ROOT / 'results/rapidity_export_20261117/s286_4525207/accepted' / cid / 'kinematics.npz'
            entry = entries[cid]
            raw_rules = archive.extractfile(entry['member']).read()
            c.need(c.responders.sha256(raw_rules).hexdigest() == entry['sha256'], 'Rules archive member SHA')
            with np.load(BytesIO(c.arch.accepted.checked(geometry, sidecars[cid]['output_sha256']))) as kin, \
                    np.load(BytesIO(raw_rules)) as rules:
                np.testing.assert_array_equal(kin['rules_keys'][:, 0], rules['rows'])
                np.testing.assert_array_equal(kin['rules_selection'], rules['selected'])
                np.testing.assert_array_equal(kin['rules_energy_GeV'], rules['energy'])
                objects = pd.MultiIndex.from_arrays([truth['Row'], truth['Id']])
                rgraph = c.arch.accepted.edge_indices(rules['edges'], objects, kin['rules_keys'])
                isolated_g = c.arch.isolation(*graph, len(objects), len(gkeys))
                isolated_r = c.arch.isolation(*rgraph, len(objects), len(rules['rows']))
                r_obj, r_cl = rgraph
                rule_keep = kin['rules_selection']
                rule_degree = np.bincount(r_obj, minlength=len(objects))
                selected_degree = np.bincount(r_obj[rule_keep[r_cl]], minlength=len(objects))
                active = (truth['Row'] < events[fi]) & truth['in_rectangle'] & (isolated_g >= 0)
                sums = np.zeros((3, len(GROUPS), len(BINS), len(FIELDS)))
                for si, seed in enumerate(c.SEEDS):
                    energy, score_keep = saved[si]
                    selected = score_keep & (energy > .3) & (energy < 4)
                    primary = np.flatnonzero(active & selected[np.maximum(isolated_g, 0)])
                    both = isolated_r[primary] >= 0
                    selected_rule = selected_degree[primary] > 0
                    has_rule = rule_degree[primary] > 0
                    categories = np.select([both & selected_rule, both & ~selected_rule,
                                            ~has_rule, ~both & ~selected_rule], [0, 1, 2, 3], default=4)
                    common = primary[categories == 0]
                    cohort_keys[si].append(np.column_stack([np.full(len(common), fi), truth['Row'][common], truth['Id'][common]]))
                    e_true = truth['Ekin'][primary]
                    residual = energy[isolated_g[primary]]-e_true
                    rule_error = np.zeros(len(primary))
                    rule_error[categories == 0] = np.abs(kin['rules_energy_GeV'][isolated_r[common]]-truth['Ekin'][common])
                    for bi, (low, high) in enumerate(BINS.values()):
                        for group in range(len(GROUPS)):
                            use = (e_true >= low) & (e_true < high) & (categories == group)
                            sums[si, group, bi] = [use.sum(), np.abs(residual[use]).sum(), residual[use].sum(), rule_error[use].sum()]
                per_file.append(sums)
            if (fi+1) % 50 == 0:
                print(f'Decomposed {fi+1}/286 files', flush=True)
    for si in range(3):
        keys = np.concatenate(cohort_keys[si])
        # The saved common cohort is restricted to the nominal true-energy range.
        observed = keys[pd.MultiIndex.from_arrays(keys.T).isin(pd.MultiIndex.from_arrays(old_keys[si].T))]
        np.testing.assert_array_equal(observed, old_keys[si])
    sums = np.asarray(per_file)
    weights = np.vstack([np.ones(len(content), np.int64), draws])
    result = summarize(sums, weights)
    c.need(result['true_0p3_to_4']['both_isolated_selected']['counts_by_seed'] == [58998, 58909, 58946], 'Common cohort count')
    common_row = result['true_0p3_to_4']['both_isolated_selected']
    np.testing.assert_allclose([common_row['rules_MAE_MeV']['value'], common_row['gnn_MAE_MeV']['value']],
                               [101.54446170270853, 73.74475944930738], atol=1e-9, rtol=0)
    output.mkdir(parents=True)
    archive_path = output / 'per_file.npz'
    np.savez_compressed(archive_path, content=content, draws=draws, events=events, sums=sums,
                        groups=GROUPS, bins=list(BINS), fields=FIELDS, seeds=c.SEEDS)
    final = {'state': 'complete', 'files': len(content), 'events': int(events.sum()),
             'scope': 'Previously inspected development SMASH; raw DynamicEdgeConv frozen70 and existing rules selection',
             'population': 'geometric primary MC neutrons isolated in full GNN graph before cuts; selected raw candidates 0.3<Ereco<4 GeV',
             'groups': GROUPS, 'true_energy_bins_GeV': BINS, 'results': result,
             'uncertainty': '400 original paired stratified whole-file draws; ratios within seed, equal seed mean within draw; SD and Q16/Q84',
             'checks': ['same common cohort MC keys and exact 101.54446/73.74476 MeV MAE replay',
                        'full own isolated GNN population partitioned without overlap',
                        'weighted MAE closure inside every seed/draw and true-energy bin'],
             'provenance': provenance | {'rules_archive_sha256': c.sha(tarpath),
                                         'common_data_sha256': assembled['data_sha256']},
             'script_sha256': c.sha(Path(__file__)), 'per_file_sha256': c.sha(archive_path)}
    c.write(output / 'results.json', final)
    for name in ['true_0p3_to_4', 'true_3.5_to_4']:
        print(name)
        for group in MAJOR:
            v=result[name][group]
            print(group, v['counts_by_seed'], 'MAE', v['gnn_MAE_MeV']['value'],
                  'SD', v['gnn_MAE_MeV']['file_sd'], 'share%', v['fraction_of_own_percent']['value'],
                  'weighted MAE', v['gnn_weighted_MAE_contribution_MeV']['value'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
