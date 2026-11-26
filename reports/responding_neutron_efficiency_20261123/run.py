"""Reconstruction conditional on an exported HGND input-track-linked signal."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import smash_architecture_reduce as arch
from reduce import export_inputs

SEEDS = arch.SEEDS
METHODS = ('rules_tof', 'dynamic_edgeconv')
SCOPES = ('all_linked', 'geometric_projection', 'geometric_projection_true_0p3_to_4')
FIELDS = ('raw_responders', 'observed_responders', 'unambiguous_coverage', 'max_one_to_one', 'any_link')
RAPIDITY = ROOT / 'reports/rapidity_export_20261117'
KIN = ROOT / 'results/rapidity_export_20261117/s286_4525207/accepted'
PRIMARY = arch.PRIMARY


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def match_counts(graph, keep, raw, observed, cohorts):
    obj, cl = graph
    full_degree = np.bincount(cl, minlength=len(keep))
    active = keep[cl]
    obj, cl = obj[active], cl[active]
    unique_source = full_degree[cl] == 1
    counts = []
    for cohort in cohorts:
        denominator = cohort & raw
        rows = denominator[obj]
        n, c = obj[rows], cl[rows]
        matrix = csr_matrix((np.ones(len(n), np.int8), (n, c)), shape=(len(raw), len(keep)))
        matched = int(np.count_nonzero(maximum_bipartite_matching(matrix, perm_type='column') >= 0))
        unambiguous = len(np.unique(obj[rows & unique_source]))
        covered = len(np.unique(n))
        response = int(denominator.sum())
        retained = int((cohort & observed).sum())
        if not 0 <= unambiguous <= matched <= covered <= retained <= response:
            raise ValueError('Response and matching counters violate nesting')
        counts.append([response, retained, unambiguous, matched, covered])
    return np.array(counts, dtype=np.int64)


def file_counts(record, kin, raw_rules):
    geometry = PRIMARY / 'result' / record['content'] / 'neutrons.npz'
    with np.load(BytesIO(arch.accepted.checked(geometry, record['files']['neutrons.npz']))) as z:
        row, tid, e, inside, raw, observed = (z[k] for k in (
            'Row', 'Id', 'Ekin', 'in_rectangle', 'raw_hit', 'observed_hit'))
        keys = np.column_stack([z['cluster_row'], z['cluster_local_id'], z['cluster_side']])
        for name, vector in [('neutron_Row', row), ('neutron_Id', tid), ('neutron_Ekin', e),
                             ('neutron_in_rectangle', inside), ('gnn_keys', keys)]:
            np.testing.assert_array_equal(kin[name], vector)
        objects = pd.MultiIndex.from_arrays([row, tid])
        if not objects.is_unique:
            raise ValueError('Duplicate primary key in an event')
        deep = arch.accepted.edge_indices(z['observed_edges'], objects, keys)
    with np.load(BytesIO(raw_rules)) as rule:
        np.testing.assert_array_equal(kin['rules_keys'][:, 0], rule['rows'])
        np.testing.assert_array_equal(kin['rules_selection'], rule['selected'])
        np.testing.assert_array_equal(kin['rules_energy_GeV'], rule['energy'])
        rule_edges = arch.accepted.edge_indices(rule['edges'], objects, kin['rules_keys'])
    for graph in (deep, rule_edges):
        np.testing.assert_array_equal(np.bincount(graph[0], minlength=len(row)) > 0, observed)
    if (observed & ~raw).any():
        raise ValueError('Candidate-level observation with no raw response')
    span = record['processed_span']
    np.testing.assert_array_equal(kin['event_in_span'], kin['event_Row'] < span)
    if kin['event_in_span'].sum() != span:
        raise ValueError('Processed event span has a gap')
    active = row < span
    cohorts = (active, active & inside, active & inside & (e >= .3) & (e < 4))
    rule_counts = match_counts(rule_edges, kin['rules_selection'], raw, observed, cohorts)
    by_seed = []
    for seed in SEEDS:
        prefix = 'dynamic_seed_' + str(seed) + '_'
        energy = kin[prefix + 'energy_GeV']
        keep = kin[prefix + 'keep70'] & (energy > .3) & (energy < 4)
        deep_counts = match_counts(deep, keep, raw, observed, cohorts)
        by_seed.append([rule_counts, deep_counts])
    return np.asarray(by_seed)


def rate_stats(counts, draws):
    weighted = np.tensordot(draws, counts, axes=1)
    rates = 100 * weighted[..., 1:] / weighted[..., :1]
    means = rates.mean(axis=1)
    delta = means[:, 1] - means[:, 0]
    out = {}
    for i, scope in enumerate(SCOPES):
        fields = {}
        for j, field in enumerate(FIELDS[1:]):
            fields[field] = {
                'percent_rules_gnn': means[0, :, i, j].tolist(),
                'file_sd_percent': means[1:, :, i, j].std(axis=0, ddof=1).tolist(),
                'delta_pp': float(delta[0, i, j]),
                'paired_file_sd_pp': float(delta[1:, i, j].std(ddof=1)),
                'paired_q16_q84_pp': np.quantile(delta[1:, i, j], [.16, .84]).tolist(),
                'paired_delta_by_seed_pp': (rates[0, :, 1, i, j] - rates[0, :, 0, i, j]).tolist(),
            }
        out[scope] = {'counts_by_seed_method_field': weighted[0, :, :, i, :].tolist(),
                      'rates': fields}
    return out


def main(output):
    seed_ref = arch.read_json(PRIMARY / 'acceptance.json')
    association = arch.read_json(PRIMARY / 'result/summary.json', seed_ref['summary_sha256'])
    records = {r['content']: r for r in association['files']}
    kin_ref = arch.read_json(KIN / 'acceptance.json')
    summary = arch.read_json(KIN / 'summary.json', kin_ref['summary_sha256'])
    kin_records = {r['content']: r for r in summary['files']}
    plan = arch.read_json(RAPIDITY / 'launch.json')
    baseline = arch.read_json(ROOT / plan['historical_plan'], plan['historical_plan_sha256'])
    tarpath, entries = export_inputs(arch.BENCHMARK / 'export_4502291', baseline['files'])
    ledger = RAPIDITY / 'scan_results/counts.npz'
    old = arch.read_json(RAPIDITY / 'scan_results/scan.json')
    with np.load(BytesIO(arch.accepted.checked(ledger, old['ledger_sha256']))) as scan:
        content, draws, tags, events = (scan[k] for k in ('content', 'weights', 'tags', 'events'))
        previous = scan['geometric'][:, :, :, 0, 0, :].sum(axis=-1)
    if not (len(content) == len(set(content)) == 286 and
            set(content) == set(records) == set(kin_records) == set(entries)):
        raise ValueError('Content identities differ across inputs')
    np.testing.assert_equal(draws.shape, (400, len(content)))
    np.testing.assert_equal(events.sum(), 1180595)
    previous_hist = PRIMARY / 'counts.npz'
    with np.load(BytesIO(arch.accepted.checked(previous_hist, seed_ref['counts_sha256']))) as z:
        hist = dict(zip(z['content'], z['hist'], strict=True))
    all_counts = []
    with tarfile.open(tarpath, 'r:') as archive:
        for i, cid in enumerate(content):
            r = records[cid]
            kpath = KIN / cid / 'kinematics.npz'
            entry = entries[cid]
            raw = archive.extractfile(entry['member']).read()
            if sha256(raw).hexdigest() != entry['sha256'] or r['processed_span'] != events[i]:
                raise ValueError(f'Rule member or span mismatch: {cid}')
            with np.load(BytesIO(arch.accepted.checked(kpath, kin_records[cid]['output_sha256']))) as kin:
                counts = file_counts(r, kin, raw)
            # Previously accepted per-file numerator and both independent response counts.
            np.testing.assert_array_equal(counts[:, :, 2, -1], previous[i])
            np.testing.assert_array_equal(counts[0, 0, 1, :2], hist[cid][1, 1, 1:3].sum(axis=-1))
            np.testing.assert_array_equal(counts[0, 0, 0, :2], hist[cid][1, :, 1:3].sum(axis=(0, 2)))
            all_counts.append(counts)
    counts = np.asarray(all_counts)
    output.mkdir(exist_ok=True, parents=True)
    ledger_out = output / 'counts.npz'
    np.savez_compressed(ledger_out, content=content, tags=tags, draws=draws, events=events,
                        counts=counts, seeds=SEEDS, methods=METHODS, scopes=SCOPES, fields=FIELDS)
    weights = np.vstack([np.ones(len(content), np.int64), draws])
    result = {'state': 'complete', 'events': int(events.sum()), 'seeds': SEEDS, 'methods': METHODS,
              'count_fields': FIELDS, 'draws': len(draws), 'scopes': rate_stats(counts, weights),
              'primary_summary_sha256': seed_ref['summary_sha256'],
              'kinematics_summary_sha256': kin_ref['summary_sha256'],
              'rules_archive_sha256': digest(tarpath), 'previous_scan_sha256': old['ledger_sha256'],
              'previous_stage_hist_sha256': seed_ref['counts_sha256'],
              'protocol_sha256': digest(HERE / 'protocol.md'), 'reducer_sha256': digest(Path(__file__)),
              'counts_sha256': digest(ledger_out)}
    (output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result['scopes']['all_linked'], indent=2))


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=HERE)
    main(ap.parse_args().output)
