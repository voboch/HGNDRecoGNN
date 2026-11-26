"""Plot measured hardness in the recorded surface 5/6 link sample."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(result_file):
    data = json.loads(result_file.read_text())['surface_domain']['surfaces_5_6']['raw_surface_links']
    data = data['windows']['open_upper']
    fig, (absolute, delta) = plt.subplots(1, 2, figsize=(9.0, 3.7), constrained_layout=True)
    settings = ('0', '18', '90')
    x = np.arange(len(settings))
    for shift, (kind, label, marker, color) in zip((-.18, 0, .18), (
            ('primary', 'Primary', 'o', '#145d8d'),
            ('secondary', 'Secondary', '^', '#986128'),
            ('primary_plus_secondary', 'Combined', 's', '#242424')), strict=True):
        series = [data['by_setting'][k]['hardness'][kind] for k in settings]
        absolute.errorbar(x + shift, [v['value'] for v in series],
                          yerr=[v['file_sd'] for v in series], fmt=marker,
                          color=color, capsize=3, label=label, markersize=5)
    absolute.set(xticks=x, xticklabels=settings, ylim=(0, 1.62),
                 xlabel=r'$S_{\mathrm{pot}}$ (MeV)',
                 ylabel=r'Hardness $R_n$', title='Hardness by potential')
    absolute.legend(loc='upper center', ncols=3, fontsize=8, frameon=False)
    pairs = ('90/0', '18/0', '90/18')
    absolute.text(.02, .02, 'Bars: bootstrap SD', transform=absolute.transAxes,
                  va='bottom', fontsize=8, color='#404040')
    for i, pair in enumerate(pairs):
        interval = data['contrast'][pair]['secondary_addition_shift_pp']
        delta.hlines(i, interval['q16'], interval['q84'], color='#145d8d', lw=1.7)
        delta.plot(interval['value'], i, 'o', color='#145d8d', markersize=5)
    delta.axvline(0, ls='--', lw=1, color='#777777')
    delta.set(yticks=x, yticklabels=pairs, ylim=(2.65, -.5),
              xlabel='Combined minus primary (percentage points)',
              ylabel='Potential pair', title='Paired change in contrast')
    delta.text(.02, .03, r'Bars: Q16–Q84', transform=delta.transAxes,
               va='bottom', fontsize=8, color='#404040')
    fig.suptitle('MC neutrons linked to signals on HGND surfaces 5/6 · linked-track energy\n'
                 r'$R_n=N(T\geq2\,\mathrm{GeV})/N(0.3\leq T<1\,\mathrm{GeV})$',
                 fontsize=11)
    for suffix in ('pdf', 'png'):
        fig.savefig(result_file.parent / f'linked_neutron_hardness.{suffix}', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_file', type=Path)
    plot(parser.parse_args().result_file)
