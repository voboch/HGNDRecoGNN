"""Pair context and historical DynamicEdgeConv on fixed development candidates."""

from argparse import ArgumentParser
from hashlib import file_digest
from io import BytesIO
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import smash_architecture_reduce as arch

spec = importlib.util.spec_from_file_location(
    'responders', HERE.parent / 'responding_neutron_efficiency_20261123/run.py')
responders = importlib.util.module_from_spec(spec)
spec.loader.exec_module(responders)

SEEDS = arch.SEEDS
ARMS = ('historical_dynamic_edgeconv', 'cluster_context')
PAIRS = {(f, int(s)) for f in range(3) for s in SEEDS}
SCOPES = responders.SCOPES
FIELDS = responders.FIELDS
# These limits are inherited from the registered ToF working range. The upper
# half-GeV slice resolves the deterioration motivating the context comparison.
ENERGY_RANGES = {'true_0p3_to_4': (.3, 4), 'true_3p5_to_4': (3.5, 4)}
STAGES = ('before_selection', 'common_score70', 'common_score70_energy')
DIAGNOSTICS = ('selected_candidates', 'responders_split', 'merged_candidates',
               'candidates_without_direct_primary', 'candidate_excess_over_matching')
TARGETS = tuple(str(v) for v in range(60, 100, 5))
KIN = ROOT / 'results/rapidity_export_20261117/s286_4525207/accepted'


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read(path, expected=None):
    return arch.read_json(path, expected)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def pinned_inputs():
    package = read(HERE / 'source_package.json')
    plan = read(HERE / 'plan.json', package['plan_sha256'])
    development = read(HERE.parent / 'smash_architecture_20261112/even_acceptance_20261116.json',
                       plan['baseline']['development_acceptance_sha256'])
    rapidity_launch = read(HERE.parent / 'rapidity_export_20261117/launch.json')
    old_acceptance = HERE.parent / 'smash_architecture_20261112/score_even_acceptance_20261116.json'
    accepted = read(old_acceptance, rapidity_launch['score_acceptance_sha256'])
    response_root = HERE.parent / 'responding_neutron_efficiency_20261123'
    response_result = read(response_root / 'results.json')
    response = np.load(BytesIO(arch.accepted.checked(response_root / 'counts.npz',
                                                   response_result['counts_sha256'])))
    primary_acceptance = read(arch.PRIMARY / 'acceptance.json')
    primary = read(arch.PRIMARY / 'result/summary.json', primary_acceptance['summary_sha256'])
    kmeta = read(KIN / 'acceptance.json')
    kinematics = read(KIN / 'summary.json', kmeta['summary_sha256'])
    need(primary_acceptance['summary_sha256'] == response_result['primary_summary_sha256']
         and kmeta['summary_sha256'] == response_result['kinematics_summary_sha256'], 'Reference bindings')
    content, draws, events = (response[k] for k in ('content', 'draws', 'events'))
    records = {r['content']: r for r in primary['files']}
    sidecars = {r['content']: r for r in kinematics['files']}
    need(len(set(content)) == len(content) == 286 and set(content) == set(plan['evaluation']['even'])
         == set(records) == set(sidecars) and events.sum() == 1_180_595 and draws.shape == (400, 286),
         'Development content, processed spans or bootstrap inventory')
    baseline = {}
    for task in range(9):
        entry = accepted['tasks'][str(task)]
        directory = Path(entry['bundle'])
        summary = read(directory / 'summary.json', entry['summary_sha256'])
        key = summary['fold'], int(summary['seed'])
        need(key in PAIRS and key not in baseline and summary['model'] == 'student_dynedge'
             and summary['state'] == 'complete' and summary['epochs'] == 30
             and summary['test_scope'] == 'even'
             and summary['source_sums_sha256'] == plan['baseline']['accepted_source_sums'],
             'Historical score identity')
        baseline[key] = (directory, summary)
    need(set(baseline) == PAIRS, 'Historical fold/seed coverage')
    provenance = {'registered_plan_sha256': package['plan_sha256'], 'source_package_sha256': sha(HERE / 'source_package.json'),
                  'historical_score_acceptance_sha256': sha(old_acceptance),
                  'historical_counts_sha256': development['ledger_sha256'],
                  'responding_results_sha256': sha(response_root / 'results.json'),
                  'responding_counts_sha256': response_result['counts_sha256'],
                  'primary_summary_sha256': primary_acceptance['summary_sha256'],
                  'kinematics_summary_sha256': kmeta['summary_sha256']}
    return package, plan, response, records, sidecars, baseline, provenance


def challenger_inputs(index_path, package, plan, baseline):
    index = read(index_path)
    need(index['schema'] == 'cluster-context-development-score-index-v1'
         and index['state'] == 'accepted' and index['scope'] == 'even'
         and index['source_sums_sha256'] == package['source_sums_sha256']
         and index['plan_sha256'] == package['plan_sha256'] and len(index['tasks']) == 9,
         'New score index identity')
    sources, bindings = {}, {}
    for entry in index['tasks']:
        directory = Path(entry['bundle'])
        if not directory.is_absolute():
            directory = index_path.parent / directory
        summary = read(directory / 'summary.json', entry['summary_sha256'])
        key = summary['fold'], int(summary['seed'])
        need(key in PAIRS and key not in sources, 'Repeated or unregistered new fold/seed')
        old = baseline[key][1]
        fitpath = Path(entry['fit_summary'])
        if not fitpath.is_absolute():
            fitpath = index_path.parent / fitpath
        fit = read(fitpath, entry['fit_summary_sha256'])
        identity = {'model': plan['model'], 'fold': key[0], 'seed': key[1], 'epochs': 30,
                    'split_sha256': plan['split_sha256'], 'source_sums_sha256': package['source_sums_sha256'],
                    'plan_sha256': package['plan_sha256'],
                    'prepare_manifest_sha256': plan['prepare']['manifest_sha256'],
                    'prepare_summary_sha256': plan['prepare']['summary_sha256'],
                    'train_files': old['train_files'], 'validation_files': old['validation_files']}
        need(all(summary[k] == v and fit[k] == v for k, v in identity.items())
             and summary['schema'] == 'smash-architecture-predictions-v1'
             and summary['state'] == fit['state'] == 'complete' and fit['scientific_seed_complete']
             and fit['epochs_committed'] == 30 and summary['test_scope'] == 'even'
             and summary['test_files'] == old['test_files']
             and summary['empty_after_cuts'] == old['empty_after_cuts']
             and summary['selection'] == fit['selection'] and summary['cuts'] == fit['cuts']
             and summary['fit_receipt_sha256'] == entry['fit_receipt_sha256'], 'New fit/scoring binding')
        need(set(summary['predictions']) == set(summary['test_files']) - set(summary['empty_after_cuts'])
             and set(summary['cuts']) == set(TARGETS), 'Prediction inventory or validation cut grid')
        for head in ('e_cls', 'e_en'):
            epoch = summary['selection'][head]
            need(isinstance(epoch, int) and 0 <= epoch < 30, 'Selected epoch')
            member = f'checkpoints/epoch_{epoch:03d}.pt'
            need(member in fit['checkpoints'], 'Selected epoch absent from fit')
            need(sha(fitpath.parent / member) == fit['checkpoints'][member], 'Selected checkpoint SHA')
        for target, cut in summary['cuts'].items():
            need(cut is None or np.any(np.isclose(cut, arch.THRESHOLD_GRID, rtol=0, atol=1e-12)),
                 f'Off-grid {target}% validation cut')
        need(summary['cuts']['70'] is not None, 'Main validation70 operating point is unavailable')
        sources[key] = (directory, summary)
        bindings[f'{key[0]}/{key[1]}'] = {
            'score_summary_sha256': entry['summary_sha256'], 'fit_receipt_sha256': entry['fit_receipt_sha256'],
            'fit_summary_sha256': entry['fit_summary_sha256'], 'selection': summary['selection'],
            'checkpoints': fit['checkpoints'], 'cuts': summary['cuts']}
    need(set(sources) == PAIRS, 'Nine complete new scientific fits required')
    return sources, {'prediction_index_sha256': sha(index_path), 'fit_bindings': bindings}


def prediction(source, cid, span, keys):
    directory, summary = source
    result = arch.PredictionSet(directory, summary['predictions'], summary['cuts'],
                                frozenset(summary['empty_after_cuts']), summary['selection'], {})
    return arch.align(result.frame(cid, span), pd.MultiIndex.from_arrays(keys.T), None, cid)


def graph_file(record, sidecar):
    cid, span = record['content'], record['processed_span']
    path = arch.PRIMARY / 'result' / cid / 'neutrons.npz'
    with np.load(BytesIO(arch.accepted.checked(path, record['files']['neutrons.npz']))) as z:
        arrays = {k: z[k] for k in ('Row', 'Id', 'Ekin', 'in_rectangle', 'raw_hit', 'observed_hit')}
        keys = np.column_stack([z['cluster_row'], z['cluster_local_id'], z['cluster_side']])
        objects = pd.MultiIndex.from_arrays([z['Row'], z['Id']])
        need(objects.is_unique and pd.MultiIndex.from_arrays(keys.T).is_unique, 'Repeated object/candidate key')
        graph = arch.accepted.edge_indices(z['observed_edges'], objects, keys)
    kpath = KIN / cid / 'kinematics.npz'
    with np.load(BytesIO(arch.accepted.checked(kpath, sidecar['output_sha256']))) as z:
        np.testing.assert_array_equal(z['gnn_keys'], keys)
        for source, target in [('neutron_Row', 'Row'), ('neutron_Id', 'Id'), ('neutron_Ekin', 'Ekin'),
                               ('neutron_in_rectangle', 'in_rectangle')]:
            np.testing.assert_array_equal(z[source], arrays[target])
        np.testing.assert_array_equal(z['event_in_span'], z['event_Row'] < span)
        need(z['event_in_span'].sum() == span and sidecar['processed_span'] == span, 'Event span inventory')
        saved = [(z[f'dynamic_seed_{s}_energy_GeV'].copy(), z[f'dynamic_seed_{s}_keep70'].copy()) for s in SEEDS]
    np.testing.assert_array_equal(np.bincount(graph[0], minlength=len(objects)) > 0, arrays['observed_hit'])
    need(not (arrays['observed_hit'] & ~arrays['raw_hit']).any(), 'Observed primary without raw signal')
    active = arrays['Row'] < span
    cohorts = (active, active & arrays['in_rectangle'],
               active & arrays['in_rectangle'] & (arrays['Ekin'] >= .3) & (arrays['Ekin'] < 4))
    isolated = arch.isolation(*graph, len(objects), len(keys))
    # Full direct graph determines isolation before any score, energy or truth-window cut.
    unique = active & arrays['in_rectangle'] & (isolated >= 0)
    return arrays, keys, graph, cohorts, isolated[unique], arrays['Ekin'][unique], saved


def diagnostics(graph, keep, raw, active, matching):
    obj, cluster = graph
    selected = keep[cluster]
    degree = np.bincount(obj[selected], minlength=len(raw))
    candidate_degree = np.bincount(cluster, minlength=len(keep))
    return [int(keep.sum()), int((active & raw & (degree > 1)).sum()),
            int((keep & (candidate_degree > 1)).sum()), int((keep & (candidate_degree == 0)).sum()),
            int(keep.sum() - matching)]


def scalar_summary(values):
    center = values.mean(axis=1)
    delta = center[:, 1] - center[:, 0]
    def stats(x):
        return {'value': float(x[0]) if np.isfinite(x[0]) else None,
                'file_sd': float(x[1:].std(ddof=1)) if np.isfinite(x).all() else None,
                'q16_q84': np.quantile(x[1:], [.16, .84]).tolist() if np.isfinite(x).all() else None,
                'invalid_draws': int((~np.isfinite(x[1:])).sum())}
    def seed_stats(x):
        return {'by_seed': [float(v) if np.isfinite(v) else None for v in x],
                'between_seed_sd': float(x.std(ddof=1)) if np.isfinite(x).all() else None}
    return {'by_arm': {name: stats(center[:, i]) | seed_stats(values[0, :, i])
                       for i, name in enumerate(ARMS)},
            'new_minus_historical': stats(delta) | seed_stats(values[0, :, 1] - values[0, :, 0])}


def response_summary(counts, weights, mask):
    sums = np.tensordot(weights[:, mask], counts[mask], axes=1)
    rates = arch.count_ratio(sums[..., 1:], sums[..., :1], 100)
    return {scope: {'counts_by_seed_arm': sums[0, :, :, si].tolist(),
                    'rates_percent': {field: scalar_summary(rates[..., si, fi])
                                      for fi, field in enumerate(FIELDS[1:])}}
            for si, scope in enumerate(SCOPES)}


def energy_summary(samples, weights, file_mask):
    file_index = np.repeat(np.arange(len(samples)), [len(v[0]) for v in samples])
    truth, energy, selection = (np.concatenate(v, axis=-1) for v in zip(*samples, strict=True))
    result = {}
    for stage in STAGES:
        result[stage] = {}
        for name, (low, high) in ENERGY_RANGES.items():
            base = (truth >= low) & (truth < high) & file_mask[file_index]
            n = np.zeros((len(weights), 3), np.int64)
            metrics = {key: np.full((len(weights), 3, 2), np.nan) for key in (
                'MAE_MeV', 'mean_residual_MeV', 'residual_sample_SD_MeV',
                'median_relative_error_percent', 'relative_Q16_Q84_halfwidth_percent')}
            for si in range(3):
                selected = base
                if stage != 'before_selection':
                    selected = selected & selection[si, :, 0].all(axis=0)
                if stage == 'common_score70_energy':
                    selected = selected & selection[si, :, 1].all(axis=0)
                files = file_index[selected]
                n[:, si] = weights @ np.bincount(files, minlength=weights.shape[1])
                for arm in range(2):
                    errors = energy[si, arm, selected] - truth[selected]
                    sums = [weights @ np.bincount(files, weights=v, minlength=weights.shape[1])
                            for v in (np.abs(errors), errors, errors**2)]
                    denominator = n[:, si]
                    metrics['MAE_MeV'][:, si, arm] = arch.count_ratio(sums[0], denominator, 1000)
                    metrics['mean_residual_MeV'][:, si, arm] = arch.count_ratio(sums[1], denominator, 1000)
                    # The width is descriptive spread of energy residuals. Bootstrap SD
                    # below describes uncertainty of that width under whole-file resampling.
                    var_numerator = sums[2] - arch.count_ratio(sums[1]**2, denominator)
                    metrics['residual_sample_SD_MeV'][:, si, arm] = 1000 * np.sqrt(np.maximum(
                        arch.count_ratio(var_numerator, denominator - 1), 0))
                    if len(errors) >= 25:
                        # The 25-object minimum follows the accepted first-hit response.
                        q16, median, q84 = arch.weighted_quantiles(errors/truth[selected], files, weights).T
                        metrics['median_relative_error_percent'][:, si, arm] = 100 * median
                        metrics['relative_Q16_Q84_halfwidth_percent'][:, si, arm] = 50 * (q84-q16)
            result[stage][name] = {'counts_by_seed': n[0].tolist(),
                                  'metrics': {key: scalar_summary(v) for key, v in metrics.items()}}
    return result


def run(args):
    need(not args.output.exists(), 'Output directory already exists')
    package, plan, response, records, sidecars, baseline, provenance = pinned_inputs()
    if args.closure:
        challenger, binding = baseline, {'mode': 'historical_predictions_used_twice_for_closure'}
    else:
        challenger, binding = challenger_inputs(args.prediction_index, package, plan, baseline)
    content, tags, events = (response[k] for k in ('content', 'tags', 'events'))
    draws = response['draws']
    with np.load(BytesIO(arch.accepted.checked(
            HERE.parent / 'smash_architecture_20261112/even_result/file_counts.npz',
            provenance['historical_counts_sha256']))) as reference:
        np.testing.assert_array_equal(content, reference['content'])
        np.testing.assert_array_equal(draws, reference['draws'])
    weights = np.vstack([np.ones(len(content), np.int64), draws])
    counts, details, samples, candidates, scans = [], [], [], [], []
    for i, cid in enumerate(content):
        record, sidecar = records[cid], sidecars[cid]
        need(record['processed_span'] == events[i], f'Processed span differs: {cid}')
        truth, keys, graph, cohorts, isolated, true_energy, saved = graph_file(record, sidecar)
        fold = sidecar['candidates']['dynamic_scores']['evaluation_fold']
        energy = np.zeros((3, 2, len(keys)))
        keep_score = np.zeros_like(energy, dtype=bool)
        file_counts, file_diagnostics, file_scan, file_candidates = [], [], [], []
        for si, seed in enumerate(SEEDS):
            old_frame = prediction(baseline[(fold, int(seed))], cid, events[i], keys)
            new_frame = prediction(challenger[(fold, int(seed))], cid, events[i], keys)
            np.testing.assert_array_equal(old_frame[['cl_label', 'e_true', 'cluster_size']],
                                          new_frame[['cl_label', 'e_true', 'cluster_size']])
            labels = old_frame.cl_label.to_numpy(bool)
            seed_counts, seed_details = [], []
            for ai, (frame, source) in enumerate(zip((old_frame, new_frame),
                         (baseline[(fold, int(seed))], challenger[(fold, int(seed))]), strict=True)):
                e = frame.e_pred_raw.to_numpy()
                passed = frame.cl_score.to_numpy() > source[1]['cuts']['70']
                energy[si, ai], keep_score[si, ai] = e, passed
                if ai == 0:
                    np.testing.assert_array_equal(e, saved[si][0])
                    np.testing.assert_array_equal(passed, saved[si][1])
                keep = passed & (e > .3) & (e < 4)
                matched = responders.match_counts(graph, keep, truth['raw_hit'], truth['observed_hit'], cohorts)
                seed_counts.append(matched)
                seed_details.append(diagnostics(graph, keep, truth['raw_hit'], cohorts[0], matched[0, 3]))
            file_counts.append(seed_counts)
            file_diagnostics.append(seed_details)
            e, score = energy[si, 1], new_frame.cl_score.to_numpy()
            file_candidates.append(arch.candidate_bands(e, keep_score[si, 1], labels))
            cutscan = []
            for target in TARGETS:
                cut = challenger[(fold, int(seed))][1]['cuts'][target]
                cutscan.append(np.full(6, -1, np.int64) if cut is None else
                               arch.candidate_bands(e, score > cut, labels))
            file_scan.append(cutscan)
        file_counts = np.asarray(file_counts)
        np.testing.assert_array_equal(file_counts[:, 0], response['counts'][i, :, 1])
        counts.append(file_counts)
        details.append(file_diagnostics)
        range_keep = keep_score & (energy > .3) & (energy < 4)
        selections = np.stack((keep_score[..., isolated], range_keep[..., isolated]), axis=2)
        samples.append((true_energy, energy[..., isolated], selections))
        candidates.append(file_candidates)
        scans.append(file_scan)
        if (i+1) % 50 == 0:
            print(f'Paired {i+1}/{len(content)} development files', flush=True)
    counts, details = np.asarray(counts), np.asarray(details)
    need(int(counts[:, 0, 0, 0, 0].sum()) == 264_222, 'Responding denominator differs')
    if args.closure:
        np.testing.assert_array_equal(counts[:, :, 0], counts[:, :, 1])
        np.testing.assert_array_equal(details[:, :, 0], details[:, :, 1])
    result = {'schema': 'cluster-context-development-reconstruction-v1',
              'state': 'historical_closure_passed' if args.closure else 'paired_development_reduction',
              'scope': 'previously inspected SMASH development files, cross-fitted; retrospective diagnostic',
              'files': len(content), 'events': int(events.sum()), 'arms': ARMS, 'seeds': SEEDS,
              'response_fields': FIELDS, 'response_scopes': SCOPES, 'diagnostic_fields': DIAGNOSTICS,
              'diagnostic_scope': 'all primary links and all selected candidates; candidate excess subtracts max matching to all raw responders',
              'candidate_selection': 'score > own frozen validation70 cut; 0.3 < raw energy < 4 GeV',
              'isolation': 'degree one on both sides of full direct-primary graph before selection',
              'uncertainty': '400 identical whole-file bootstrap draws, seed rates averaged within draw; SD and Q16/Q84',
              'energy_ranges_GeV': ENERGY_RANGES, 'provenance': provenance | binding,
              'reducer_sha256': sha(Path(__file__)), 'source_checks': 'candidate keys, native targets, sizes, spans, baseline energies and masks exact'}
    result['response'] = {}
    result['energy'] = {}
    for setting, mask in {'pooled': np.ones(len(content), bool),
                           **{name: tags == tag for name, tag in arch.TAGS.items()}}.items():
        result['response'][setting] = response_summary(counts, weights, mask)
        result['energy'][setting] = energy_summary(samples, weights, mask)
    result['diagnostics_counts_by_seed_arm'] = details.sum(axis=0).tolist()
    args.output.mkdir(parents=True)
    archive = args.output / 'counts.npz'
    np.savez_compressed(archive, content=content, tags=tags, events=events, draws=draws,
                        counts=counts, diagnostics=details, candidate_counts=np.asarray(candidates),
                        scan_counts=np.asarray(scans), targets=TARGETS, seeds=SEEDS, arms=ARMS,
                        candidate_count_keys=('soft', 'hard', 'overflow', 'total', 'native_positive', 'at_soft_floor'))
    result['counts_sha256'] = sha(archive)
    write(args.output / 'results.json', result)
    if not args.closure:
        write(args.output / 'rn_receipt.json', {
            'scope': 'even', 'model': plan['model'], 'energy': 'raw', 'score_predicate': '>',
            'counts_sha256': result['counts_sha256'], 'historical_counts_sha256': provenance['historical_counts_sha256'],
            'fit_bindings': {k: {name: value for name, value in entry.items() if name != 'score_summary_sha256'}
                             for k, entry in binding['fit_bindings'].items()},
            'cuts': {target: {f'{fold}/{seed}': summary['cuts'][target]
                              for (fold, seed), (_, summary) in challenger.items()} for target in TARGETS}})
    print(result['state'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--closure', action='store_true')
    choice.add_argument('--prediction-index', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
