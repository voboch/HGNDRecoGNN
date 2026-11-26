"""Paired fixed-70 and development-frozen raw-energy hardness reduction.

Consumes accepted file counts; never trains, scores, generates draws or changes
historical exports. The inherited 60--95 grid, energy bands and width ceiling
come from smash_architecture_20261112/even_result/frozen_policy.json.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HIST = ROOT / 'reports/smash_architecture_20261112'
PINS = {'even': '0781663d4b830b2da2cae3dd2edcaf28d140635e375914ee289bed4b796ee53a',
        'odd': '632e168f12f91829b8750a22aebc099ebd5e80280be5fd002df07e548e647ca3'}
POLICY_SHA = '8587f2bbdc750adc619daa46d4c707694c6416e652ef0e0dd372e81f56570f69'
TARGETS = tuple(str(i) for i in range(60, 100, 5))
SEEDS = ('42', '123', '456')
BASELINE = 'student_dynedge'
CONTEXT = 'student_dynedge_context'
BANDS = ('soft', 'hard', 'overflow', 'total', 'native_positive', 'at_soft_floor')
TAGS = {'0': 'zeroSpot', '18': 'defaultSpot', '90': 'bigSpot'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path).resolve()
    require(path.is_relative_to(HERE), 'Output must stay under cluster_context_20261123')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write('\n')


def historical(scope):
    path = HIST / f'{scope}_result/file_counts.npz'
    require(digest(path) == PINS[scope], 'Historical count archive changed')
    with np.load(path, allow_pickle=False) as z:
        keys = ['content', 'tags', 'draws', 'truth', 'candidate_counts',
                'alternative_candidate_counts', 'models', 'seeds']
        data = {k: z[k] for k in keys}
    require(tuple(data['seeds']) == SEEDS, 'Historical seed order')
    require(data['draws'].shape == (400, len(data['content'])), 'Historical draw shape')
    require(len(set(data['content'])) == len(data['content']), 'Duplicate content')
    data['baseline_index'] = list(data['models']).index(BASELINE)
    return data


def ratio(a, b, scale=1):
    return np.divide(scale * a, b, where=b > 0,
                     out=np.full(np.broadcast_shapes(a.shape, b.shape), np.nan))


def stats(x):
    good = np.isfinite(x)
    out = {'value': float(x[0]) if good[0] else None,
           'invalid_draws': int((~good[1:]).sum()),
           'file_sd': None, 'q16': None, 'q84': None}
    if good.all():
        lo, hi = np.quantile(x[1:], [.16, .84])
        out.update(file_sd=float(np.std(x[1:], ddof=1)), q16=float(lo), q84=float(hi))
    return out


def totals(data, counts):
    weights = np.vstack([np.ones(len(data['content']), dtype=np.int64), data['draws']])
    return {setting: np.tensordot(weights[:, data['tags'] == tag],
                                 counts[data['tags'] == tag], axes=1)
            for setting, tag in TAGS.items()}


def contrasts(data, counts, tail=True):
    summed = totals(data, counts)
    rn = {s: ratio(v[..., 1] + (v[..., 2] if tail else 0), v[..., 0])
          for s, v in summed.items()}
    return ratio(rn['90'], rn['0'], 100) - 100, rn, summed


def seed_values(x):
    return [float(v) if np.isfinite(v) else None for v in x]


def comparison(data, baseline, context):
    result = {}
    for window, tail in [('open_upper', True), ('within_reach', False)]:
        mc, mc_rn, mc_n = contrasts(data, data['truth'], tail)
        old, old_rn, old_n = contrasts(data, baseline, tail)
        new, new_rn, new_n = contrasts(data, context, tail)
        old_mean, new_mean = old.mean(axis=1), new.mean(axis=1)
        old_shift, new_shift = old_mean - mc, new_mean - mc
        old_stat, new_stat = stats(old_mean), stats(new_mean)
        delta = new_mean - old_mean
        result[window] = {
            'pair': '90/0', 'geometric_mc_contrast_percent': stats(mc),
            'baseline_contrast_percent': old_stat | {'by_seed': seed_values(old[0])},
            'context_contrast_percent': new_stat | {'by_seed': seed_values(new[0])},
            'baseline_minus_mc_pp': stats(old_shift),
            'context_minus_mc_pp': stats(new_shift),
            'context_minus_baseline_pp': stats(delta) | {'by_seed': seed_values(new[0] - old[0])},
            'signed_mc_shift_change_pp': stats(new_shift - old_shift),
            'absolute_mc_shift_change_pp': stats(np.abs(new_shift) - np.abs(old_shift)),
            'contrast_file_sd_change_pp': (new_stat['file_sd'] - old_stat['file_sd']
                                          if new_stat['file_sd'] is not None and old_stat['file_sd'] is not None else None),
            'settings': {s: {
                'mc_counts': mc_n[s][0].tolist(),
                'baseline_counts_by_seed': old_n[s][0].tolist(),
                'context_counts_by_seed': new_n[s][0].tolist(),
                'mc_Rn': stats(mc_rn[s]),
                'baseline_Rn': stats(old_rn[s].mean(axis=1)),
                'context_Rn': stats(new_rn[s].mean(axis=1)),
                'baseline_Rn_by_seed': seed_values(old_rn[s][0]),
                'context_Rn_by_seed': seed_values(new_rn[s][0]),
            } for s in TAGS},
        }
    return result


def validate_counts(a, shape, missing=False):
    require(a.shape == shape and np.issubdtype(a.dtype, np.integer), 'Count axes/dtype differ')
    require(np.all(a >= (-1 if missing else 0)), 'Negative counts')
    if missing:
        require(np.all((a >= 0).all(axis=-1) | (a == -1).all(axis=-1)), 'Partial missing count row')
    good = (a >= 0).all(axis=-1)
    require(np.all((a[..., 0] + a[..., 1] + a[..., 2])[good] <= a[..., 3][good]), 'Band counts exceed total')
    require(np.all(a[..., 4][good] <= a[..., 3][good]), 'Positive count exceeds total')


def load_context(path, receipt_path, scope, data):
    receipt = read(receipt_path)
    require(receipt['scope'] == scope and receipt['model'] == CONTEXT, 'Receipt model/scope')
    require(receipt['counts_sha256'] == digest(path), 'Context counts digest differs')
    require(receipt['historical_counts_sha256'] == PINS[scope], 'Reference population binding differs')
    require(receipt['energy'] == 'raw' and receipt['score_predicate'] == '>', 'Energy/score convention')
    fits = receipt['fit_bindings']
    require(set(fits) == {f'{f}/{s}' for f in range(3) for s in SEEDS}, 'Need all nine fit identities')
    require(all(isinstance(v, dict) and v for v in fits.values()), 'Empty fit identity')
    with np.load(path, allow_pickle=False) as z:
        require(np.array_equal(z['content'], data['content']), 'Context content order differs')
        require(tuple(z['seeds']) == SEEDS, 'Context seed order differs')
        require(tuple(z['candidate_count_keys']) == BANDS, 'Context bands differ')
        arrays = {k: z[k] for k in z.files}
    validate_counts(arrays['candidate_counts'], (len(data['content']), 3, 6))
    require(set(receipt['cuts']['70']) == set(fits), 'Missing fixed-70 cuts')
    require(all(v is not None and 0 <= v <= 1 for v in receipt['cuts']['70'].values()), 'Unavailable fixed-70 cut')
    return arrays, receipt


def select_policy(data, scan, cuts, cap):
    validate_counts(scan, (len(data['content']), 3, len(TARGETS), 6), missing=True)
    rows = []
    for i, target in enumerate(TARGETS):
        counts = scan[:, :, i]
        valid = (counts >= 0).all() and target in cuts and set(cuts[target]) == {f'{f}/{s}' for f in range(3) for s in SEEDS} and all(v is not None and 0 <= v <= 1 for v in cuts[target].values())
        metric = None
        if valid:
            values, _, summed = contrasts(data, counts)
            valid = all(np.all(v[..., 0] > 0) and np.all(v[..., 1] + v[..., 2] > 0) for v in summed.values())
            if valid:
                metric = stats(values.mean(axis=1))
        eligible = bool(valid and metric['file_sd'] is not None and metric['file_sd'] <= cap)
        rows.append({'target': target, 'valid_positive_bands': bool(valid), 'eligible': eligible,
                     'contrast_percent': metric})
    choice = max((r for r in rows if r['eligible']),
                 key=lambda r: (r['contrast_percent']['value'], -int(r['target'])), default=None)
    return choice['target'] if choice else None, rows


def freeze(args):
    # This branch never opens retrospective inputs.
    data = historical('even')
    arrays, receipt = load_context(args.counts, args.receipt, 'even', data)
    require(tuple(arrays['targets']) == TARGETS, 'Scan target order differs')
    require(np.array_equal(arrays['scan_counts'][:, :, TARGETS.index('70')], arrays['candidate_counts']), 'Scan70 differs from fixed70')
    historical_policy_path = HIST / 'even_result/frozen_policy.json'
    require(digest(historical_policy_path) == POLICY_SHA, 'Historical frozen policy changed')
    original = read(historical_policy_path)
    cap = original['ceiling_file_sd_pp']
    target, scan = select_policy(data, arrays['scan_counts'], receipt['cuts'], cap)
    mi = data['baseline_index']
    result = {'schema': 'cluster-context-rn-freeze-v1', 'phase': 'development_frozen',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'historical_policy_sha256': digest(historical_policy_path),
              'historical_counts_sha256': PINS['even'],
              'development_counts_sha256': digest(args.counts),
              'development_receipt_sha256': digest(args.receipt),
              'fit_bindings': receipt['fit_bindings'], 'fixed70_cuts': receipt['cuts']['70'],
              'baseline_target': original['selected_targets'][BASELINE],
              'context_target': target, 'context_cuts': receipt['cuts'].get(target),
              'ceiling_file_sd_pp': cap, 'scan': scan,
              'selection_rule': 'maximize signed 90/0 contrast subject to fixed file-SD ceiling; lower target on ties',
              'fixed70': comparison(data, data['candidate_counts'][:, :, mi], arrays['candidate_counts'])}
    write(args.output, result)


def retrospective(args):
    # Freeze is checked before opening any retrospective count arrays.
    require(args.freeze_sha256 and digest(args.freeze) == args.freeze_sha256, 'Frozen policy digest required/mismatch')
    frozen = read(args.freeze)
    require(frozen['schema'] == 'cluster-context-rn-freeze-v1' and frozen['phase'] == 'development_frozen', 'Invalid freeze')
    require(frozen['historical_policy_sha256'] == POLICY_SHA == digest(HIST / 'even_result/frozen_policy.json'), 'Historical policy changed')
    data = historical('odd')
    arrays, receipt = load_context(args.counts, args.receipt, 'odd', data)
    require(receipt['freeze_sha256'] == args.freeze_sha256, 'Scoring was not bound to this freeze')
    require(receipt['fit_bindings'] == frozen['fit_bindings'], 'Fits changed after freeze')
    require(receipt['cuts']['70'] == frozen['fixed70_cuts'], 'Fixed-70 cuts changed')
    mi = data['baseline_index']
    result = {'schema': 'cluster-context-rn-result-v1', 'phase': 'retrospective',
              'freeze_sha256': args.freeze_sha256, 'counts_sha256': digest(args.counts),
              'receipt_sha256': digest(args.receipt), 'historical_counts_sha256': PINS['odd'],
              'uncertainty': '400 shared stratified whole-file draws; sample SD ddof=1; fixed models; seeds averaged within each replicate',
              'events': 1165216, 'files': len(data['content']),
              'width_note': 'SD(context contrast)-SD(baseline contrast); distinct from SD of paired contrast difference',
              'signed_change_note': '(C_context-C_MC)-(C_baseline-C_MC); positive means larger signed contrast, not necessarily closer to MC',
              'fixed70': comparison(data, data['candidate_counts'][:, :, mi], arrays['candidate_counts']),
              'width_aware': None}
    target = frozen['context_target']
    if target is not None:
        require(receipt['policy_target'] == target and receipt['cuts'][target] == frozen['context_cuts'], 'Policy changed after freeze')
        validate_counts(arrays['policy_counts'], (len(data['content']), 3, 6))
        if target == '70':
            require(np.array_equal(arrays['policy_counts'], arrays['candidate_counts']), 'Policy70 differs from fixed70')
        result['width_aware'] = comparison(data, data['alternative_candidate_counts'][:, :, mi], arrays['policy_counts'])
    else:
        result['width_aware_unavailable_reason'] = 'No admissible development target; fixed70 retained'
    write(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze-development', 'retrospective'])
    parser.add_argument('--counts', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--freeze-sha256')
    args = parser.parse_args()
    (freeze if args.phase == 'freeze-development' else retrospective)(args)


if __name__ == '__main__':
    main()
