"""Count entrance-link composition on the pinned SMASH development events."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
ROOT = REPORTS.parent
sys.path[:0] = [str(ROOT.parent), str(REPORTS / 'cluster_context_20261123'),
                str(REPORTS / 'rule_tof_benchmark_20261110')]
import compare_reconstruction as rec
import rn_reduce as rn
from rule import reconstruct
from HGNDRecoGNN.data.smash_transfer import TIME_NS, _ordered
from HGNDRecoGNN.scripts import audit_smash_sources as audit

METHODS = ('rules', 'gnn')
DOMAINS = ('entrance_side_5_6', 'other_saved_surfaces', 'all_saved_surfaces')
PARTITION = ('primary_neutrons_only', 'nonprimary_neutrons_only',
             'both_neutron_generations_only', 'other_particles_only',
             'neutron_and_other_particles', 'unresolved_or_no_domain_link')
VISIBILITY = ('side5_6_only', 'other_surfaces_only', 'both', 'no_resolved_links')
SPECIES = ('neutron', 'proton', 'charged_pion', 'photon', 'electron_positron',
           'muon', 'ion_fragment', 'other_pdg')
NEUTRON_STATUS = ('primary_neutrons', 'nonprimary_neutrons', 'neutrons_unknown_parent')
GROUPS = (PARTITION, SPECIES, NEUTRON_STATUS)
CATEGORIES = ('partition', 'any_link_species', 'any_neutron_status')
WINDOWS = ('all_candidates', 'reconstructed_0p3_to_4', 'reconstructed_soft_0p3_to_1',
           'reconstructed_hard_2_to_4')
# Energy windows are inherited from the common reconstructed-energy reach and
# the accepted hardness soft and bounded hard bands; no retuning here.
PILOT = 'bigSpot/10943245/0001'


def species(pdg):
    values = np.abs(pdg)
    # Nuclear PDG codes have the format 10LZZZAAAI; make fragments independent
    # of proton counts. Antiprotons, if present, stay in other_pdg.
    return (pdg == 2112, pdg == 2212, values == 211, pdg == 22, values == 11,
            values == 13, (values >= 1_000_000_000) & (values < 2_000_000_000))


def any_mask(cluster, mask, n):
    return np.bincount(cluster[mask], minlength=n) > 0


def domains(frame, cluster, n):
    pdg = frame.PDG.to_numpy(np.int64)
    side = frame.Side.to_numpy(np.int64)
    parent = frame.fMotherId.to_numpy()
    resolved = (frame.Id.to_numpy() >= 0) & (pdg != 0) & (side > 0)
    front = resolved & np.isin(side, (5, 6))
    flank = resolved & ~np.isin(side, (5, 6))
    groups = species(pdg)
    species_masks = (*groups, ~np.logical_or.reduce(groups))
    result = []
    for mask in (front, flank, resolved):
        have = [any_mask(cluster, mask & group, n) for group in species_masks]
        neutron = have[0]
        other = np.logical_or.reduce(have[1:])
        primary, secondary, unknown = [
            any_mask(cluster, mask & groups[0] & select, n)
            for select in (parent == -1, parent >= 0, ~(np.isfinite(parent) & (parent >= -1)))
        ]
        # A neutron with unresolved generation stays unresolved unless a
        # resolved non-neutron link also establishes a mixed-species candidate.
        n_only = neutron & ~other & ~unknown
        category = (n_only & primary & ~secondary, n_only & secondary & ~primary,
                    n_only & primary & secondary, other & ~neutron, other & neutron,
                    ~np.logical_or.reduce((n_only & (primary | secondary), other)))
        if not np.all(np.sum(category, axis=0) == 1):
            raise ValueError('Entrance classes do not partition candidates')
        result.append(np.asarray((*category, *have, primary, secondary, unknown)))
    a, b = any_mask(cluster, front, n), any_mask(cluster, flank, n)
    visibility = np.asarray((a & ~b, b & ~a, a & b, ~a & ~b))
    return np.asarray(result), visibility, (front, flank, resolved), species_masks


def linked_inventory(frame, masks, particle):
    counts = []
    for mask in masks:
        out = []
        for group in particle:
            f = frame.loc[mask & group, ['Row', 'Id', 'PDG', 'fMotherId']]
            # A reconstructed event can have several hit links from the same
            # entering track or crossings on several saved surfaces.
            pdg = f.drop_duplicates(['Row', 'Id', 'PDG'])
            out.extend((len(pdg), (pdg.fMotherId == -1).sum(),
                        (pdg.fMotherId >= 0).sum(), len(f)))
        counts.append(out)
    return np.asarray(counts)


def selected_masks(energy, keep):
    return (np.ones(len(keep), dtype=bool), keep, keep & (energy < 1),
            keep & (energy >= 2))


def compute(input_record):
    cid, span, raw, side, cuts, accepted_bands = input_record
    torch.set_num_threads(1)
    part = cid.split('/')[-1]
    paths = tuple(raw / cid / f'{part}_{kind}.csv' for kind in ('hits', 'vacs'))
    for path, kind in zip(paths, ('hits', 'vacs'), strict=True):
        rec.need(rec.sha(path) == side['source_sha256'][kind], f'{cid}: raw SHA {kind}')
    hits, links = (audit.read_csv(paths[0], audit.HITS), audit.read_csv(paths[1], audit.VACS))
    _, obs, rejected = audit.observe(hits, links, '/'.join(cid.split('/')[1:])+'_hits.csv')
    rec.need(rejected == 0 and obs.Row.max() < span, f'{cid}: observation population')
    frame, rows, side_ids = _ordered(obs)
    glabels = audit.native_components(frame, time_window=TIME_NS)
    # Match the earliest original-time hit and local candidate index before
    # indexing scores. Replay the separate spatial ToF components as accepted.
    times = hits.set_index(['Row', 'Instance']).fTime.loc[
        pd.MultiIndex.from_frame(frame[['Row', 'Instance']])].to_numpy()
    order = np.lexsort((frame.Instance.to_numpy(), times, glabels))
    _, starts = np.unique(glabels[order], return_index=True)
    heads = order[starts]
    indexes = pd.Series(rows[heads]).groupby([rows[heads], side_ids[heads]]).cumcount()
    keys = np.column_stack((rows[heads], indexes, side_ids[heads]))
    rlabels, rrows, re, rsel, _, _ = reconstruct(obs[audit.HITS])
    combined, visibility = [], []
    with np.load(BytesIO(rec.arch.accepted.checked(
            rec.KIN / cid / 'kinematics.npz', side['output_sha256']))) as z:
        np.testing.assert_array_equal(z['gnn_keys'], keys)
        np.testing.assert_array_equal(z['gnn_head_instance'], frame.Instance.to_numpy()[heads])
        np.testing.assert_array_equal(z['gnn_cluster_size'], np.bincount(glabels))
        np.testing.assert_array_equal(z['gnn_time_input_ns'], frame.fTime.to_numpy()[heads])
        np.testing.assert_array_equal(z['rules_keys'][:, 0], rrows)
        np.testing.assert_array_equal(z['rules_energy_GeV'], re)
        np.testing.assert_array_equal(z['rules_selection'], rsel)
        inv_obs = None
        for df, cluster, n in ((obs, rlabels, len(re)), (frame, glabels, len(keys))):
            matrix, vis, links_masks, groups = domains(df, cluster, n)
            if inv_obs is None:
                inv_obs = linked_inventory(df, links_masks, groups)
            combined.append(matrix)
            visibility.append(vis)
        values = []
        pilot = None
        for si, seed in enumerate(rec.SEEDS):
            pref = f'dynamic_seed_{seed}_'
            ge = z[pref+'energy_GeV']
            passed = z[pref+'score'] > cuts[si]
            np.testing.assert_array_equal(
                rec.arch.candidate_bands(ge, passed, z['gnn_native_label'].astype(bool)),
                accepted_bands[si], err_msg=cid)
            gsel = passed & (ge > .3) & (ge < 4)
            bymethod = []
            for mat, vis, energy, keep in zip(combined, visibility, (re, ge), (rsel, gsel), strict=True):
                windows = []
                for sel in selected_masks(energy, keep):
                    windows.append(np.column_stack((
                        np.full((len(DOMAINS),), sel.sum()), mat[:, :, sel].sum(axis=-1),
                        np.broadcast_to(vis[:, sel].sum(axis=-1), (len(DOMAINS), len(VISIBILITY))))))
                bymethod.append(windows)
            values.append(bymethod)
            if cid == PILOT and si == 0:
                primary, secondary = combined[1][0, len(PARTITION)+len(SPECIES):][:2]
                counts = {'primary_only': int((gsel & primary & ~secondary).sum()),
                          'nonprimary_only': int((gsel & ~primary & secondary).sum()),
                          'both': int((gsel & primary & secondary).sum()),
                          'neither': int((gsel & ~primary & ~secondary).sum())}
                pilot = {'events': span, 'seed': int(seed), 'resolved_fold_cut': cuts[si],
                         'all_clusters': len(ge), 'selected_clusters': int(gsel.sum()),
                         'entrance_link_counts': counts}
    raw_frame = hits.loc[(hits.Row < span) & (hits.fELoss > 0), ['Row', 'Instance']].merge(
        links, on=['Row', 'Instance'], how='left', validate='one_to_one')
    ok = raw_frame.Id.notna() & raw_frame.PDG.notna() & raw_frame.Side.notna()
    raw_int = raw_frame.loc[ok].copy()
    raw_pdg = raw_int.PDG.to_numpy(np.int64)
    raw_res = (raw_int.Id.to_numpy() >= 0) & (raw_pdg != 0) & (raw_int.Side.to_numpy() > 0)
    raw_front = np.isin(raw_int.Side, (5, 6))
    particles = species(raw_pdg)
    inv_raw = linked_inventory(raw_int, (raw_res & raw_front, raw_res & ~raw_front, raw_res),
                               (*particles, ~np.logical_or.reduce(particles)))
    all_pdgs = sorted(set(raw_pdg[raw_res].tolist()))
    return (cid, np.asarray(values, dtype=np.int64), np.asarray((inv_raw, inv_obs)), pilot,
            all_pdgs, (len(raw_frame), int(ok.sum()), len(obs)))


def rounded(value):
    return float(value)


def stats(metric):
    q16, q84 = np.quantile(metric[1:], [.16, .84])
    return (rounded(metric[0]), rounded(metric[1:].std(ddof=1)), rounded(q16), rounded(q84))


def summarize(counts, weights, event_counts):
    # Aggregate file counts first. Seed-average within each resample instead of
    # treating the same events under different training seeds as independent.
    denom = weights @ event_counts
    samples = np.tensordot(weights, counts, axes=(1, 0))
    percentages = 100 * samples[..., 1:] / samples[..., :1]
    rates = samples[..., 1:] / denom[:, None, None, None]
    report = {'candidate_count_by_seed': {m: samples[0, :, i, 0].tolist() for i, m in enumerate(METHODS)}}
    start = 0
    for category, group in zip((*CATEGORIES, 'link_visibility'), (*GROUPS, VISIBILITY), strict=True):
        report[category] = {}
        for col, name in enumerate(group, start):
            entry = {method: {'count_by_seed': samples[0, :, i, col+1].tolist(),
                              'percentage': rounded(percentages[0, :, i, col].mean()),
                              'percentage_by_seed': percentages[0, :, i, col].tolist(),
                              'per_event': rounded(rates[0, :, i, col].mean())}
                     for i, method in enumerate(METHODS)}
            delta = (percentages[:, :, 1, col] - percentages[:, :, 0, col]).mean(axis=1)
            diff, sd, low, high = stats(delta)
            entry['gnn_minus_rules'] = {'percentage_pp': diff, 'paired_sd_pp': sd,
                                       'q16_pp': low, 'q84_pp': high}
            report[category][name] = entry
        start += len(group)
    return report


def run(raw, output, workers, pilot_only=False):
    package, plan, respond, _, sidecars, baseline, provenance = rec.pinned_inputs()
    policy_path = rn.HIST/'even_result/frozen_policy.json'
    policy = rec.read(policy_path, rn.POLICY_SHA)
    rec.need(policy['selected_targets'][rn.BASELINE] == '75', 'Frozen GNN operating point')
    history = rn.historical('even')
    contents, event_counts, draws = (respond[key] for key in ('content', 'events', 'draws'))
    np.testing.assert_array_equal(history['content'], contents)
    np.testing.assert_array_equal(history['draws'], draws)
    accepted = history['alternative_candidate_counts'][:,:,history['baseline_index'],rn.TARGETS.index('75')]
    data = []
    for i, cid in enumerate(contents):
        if pilot_only and cid != PILOT:
            continue
        side = sidecars[cid]
        fold = side['candidates']['dynamic_scores']['evaluation_fold']
        cuts = tuple(baseline[fold, int(seed)][1]['cuts']['75'] for seed in rec.SEEDS)
        rec.need(all(policy['cuts'][f'student_dynedge/{fold}/{seed}'] == cut
                     for seed,cut in zip(rec.SEEDS, cuts, strict=True)), 'Frozen cuts differ')
        data.append((str(cid), int(event_counts[i]), raw, side, cuts, accepted[i]))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for value in pool.map(compute, data):
            rows.append(value)
            if len(rows) % 24 == 0:
                print(f'Checked {len(rows)}/{len(data)} event groups', flush=True)
    cids, counts, inv, pilots, pdgs, raw_checks = zip(*rows, strict=True)
    pilot = next(p for p in pilots if p is not None)
    proof = ROOT.parent/'HGNDPaper/output/presentations/collaboration_202612/event_pilot.json'
    original = rec.read(proof)
    expected = [pilot['events'] == original['processed_events'],
                pilot['resolved_fold_cut'] == original['cut'],
                *(pilot[key] == original[key] for key in ('all_clusters', 'selected_clusters', 'entrance_link_counts'))]
    rec.need(all(expected), 'Historical pilot counters differ')
    pilot['independent_replay_agrees'] = True
    pilot['reference_sha256'] = rec.sha(proof)
    if pilot_only:
        rec.write(output, pilot)
        return
    np.testing.assert_array_equal(cids, contents)
    weights = np.vstack([np.ones(len(contents), int), draws])
    values = np.asarray(counts)
    report = {'events': int(event_counts.sum()), 'groups': len(contents),
              'seeds': [int(seed) for seed in rec.SEEDS], 'methods': METHODS, 'pilot': pilot,
              'domains': {}, 'raw_positive_link_entry_check': np.sum(raw_checks, axis=0).tolist(),
              'raw_positive_link_entry_check_keys': ['positive_cells', 'pdg_id_side_fields_present',
                                                     'observed_cells_after_preselection'],
              'raw_positive_pdg_codes_seen': sorted(set().union(*pdgs)),
              'track_inventory_fields': ['unique_linked_tracks_by_species',
                                         'primary_linked_tracks_by_species',
                                         'nonprimary_linked_tracks_by_species', 'hit_links_by_species'],
              'track_inventory_species': SPECIES,
              'selection': 'Frozen validation-precision target 75%, uncalibrated DynamicEdgeConv with common rules window 0.3<Treco<4 GeV',
              'scope': 'One saved entrance link per (event, hit instance); absence of other link types does not identify pure signal or physical background. No full entrance denominator or material ancestry. Candidate counts use one physical event per processed Row.',
              'inference': '400 paired accepted whole-file resamples with equal three-seed means within each draw through fixed selected scores',
              'provenance': provenance | {'frozen_policy_sha256': rn.POLICY_SHA,
                                         'composition_code_sha256': rec.sha(Path(__file__)),
                                         'observations_source_sha256': rec.sha(Path(audit.__file__))}}
    inv = np.sum(inv, axis=0).reshape((2, len(DOMAINS), len(SPECIES), 4))
    for i, domain in enumerate(DOMAINS):
        report['domains'][domain] = {
            'raw_positive_link_inventory': inv[0, i].tolist(),
            'observed_link_inventory': inv[1, i].tolist(),
            **{window: summarize(values[:, :, :, j, i, :], weights, event_counts)
               for j, window in enumerate(WINDOWS)}
        }
    # Keep a compact file-level count ledger for independent paired replay.
    ledger = output.with_suffix('.npz')
    rec.need(not ledger.exists(), 'Output ledger already exists')
    np.savez_compressed(ledger, content=contents, events=event_counts, draws=draws,
                        seed=rec.SEEDS, method=METHODS, windows=WINDOWS, domains=DOMAINS,
                        composition=values, inventory_by_file=np.array([row[2] for row in rows]))
    report['provenance']['counts_ledger_sha256'] = rec.sha(ledger)
    rec.write(output, report)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--workers', default=3, type=int)
    cli.add_argument('--pilot-only', action='store_true')
    args = cli.parse_args()
    rec.need(not args.output.exists(), 'Output report already exists')
    run(args.raw, args.output, args.workers, args.pilot_only)
