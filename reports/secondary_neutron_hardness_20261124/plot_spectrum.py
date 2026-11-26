"""Draw the MC and reconstructed energy spectra from the checked histogram ledger."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

PRIMARY, SECONDARY, MIXED, OTHER, TOTAL = '#5c89b0', '#df9b48', '#916fa7', '#d5d8de', '#202631'
EDGECOLOR = '#485464'
TEXT = '#263142'
CONTEXT = r'SMASH Xe+Cs, 2.87 GeV per nucleon  ·  {events:,} development events  ·  saved surfaces 5/6'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': TEXT,
    'axes.labelcolor': TEXT, 'axes.titlecolor': TEXT, 'axes.edgecolor': EDGECOLOR,
    'xtick.color': TEXT, 'ytick.color': TEXT, 'xtick.direction': 'in',
    'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'hatch.linewidth': .55, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
})


def ratio(num, denom):
    return np.divide(num, denom, out=np.full_like(num, np.nan, dtype=float), where=denom > 0)


def distribution(draws, counts, events, edges):
    # counts has block, seed, category, energy axes. Average the fixed-seed
    # yields and fractions separately. Rules and MC have a singleton seed axis.
    density = counts.sum(axis=0).mean(axis=0) * 1000 / (events.sum() * np.diff(edges))
    sampled = np.tensordot(draws.astype(float), counts, axes=1)
    replicas = ratio(sampled[:, :, 1], sampled.sum(axis=2)).mean(axis=1)
    summed = counts.sum(axis=0)
    fraction = ratio(summed[:, 1], summed.sum(axis=1)).mean(axis=0)
    visible = np.isfinite(fraction)
    spread = np.full_like(fraction, np.nan)
    spread[visible] = replicas[:, visible].std(axis=0, ddof=1)
    return density, fraction, spread


def legend(fig, groups):
    handles = [Line2D([], [], color=TOTAL, lw=1.5, label='Total')]
    handles += [Patch(facecolor=color, edgecolor=EDGECOLOR, hatch=hatch, label=name)
                for name, color, hatch in groups]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .891),
               frameon=False, ncols=len(handles), columnspacing=1.6, handletextpad=.5)


def header(fig, title, events):
    fig.text(.08, .965, title, va='top', fontsize=17, fontweight='bold')
    fig.text(.08, .919, CONTEXT.format(events=int(events.sum())), va='top', fontsize=10.5)


def panel(spectrum, composition, density, frac, spread, edges, groups):
    floor = np.zeros(len(edges) - 1)
    for values, (_, color, hatch) in zip(density, groups, strict=True):
        top = floor + values
        spectrum.stairs(top, edges, baseline=floor, fill=True,
                        color=color, edgecolor=EDGECOLOR, linewidth=.5, hatch=hatch)
        floor = top
    spectrum.stairs(floor, edges, baseline=None, color=TOTAL, lw=1.45)
    composition.fill_between(edges, np.r_[frac - spread, (frac - spread)[-1]],
                             np.r_[frac + spread, (frac + spread)[-1]],
                             step='post', color=SECONDARY, alpha=.40, linewidth=0)
    composition.stairs(frac, edges, baseline=None, color='#975015', lw=1.6)
    spectrum.set_ylim(bottom=0)
    composition.set(xlim=(0, 4), ylim=(0, 1), yticks=[0, .5, 1])
    composition.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    composition.xaxis.set_major_locator(MultipleLocator(.5))
    for ax in spectrum, composition:
        ax.xaxis.set_minor_locator(MultipleLocator(.1))
        ax.tick_params(which='minor', length=2, direction='in', top=True)
    spectrum.tick_params(labelbottom=False)


def save(fig, path):
    for suffix in ('.pdf', '.png'):
        fig.savefig(path.with_suffix(suffix), dpi=200)
    plt.close(fig)


def plot(ledger):
    with np.load(ledger) as data:
        edges, events, draws = (data[key] for key in ('edges', 'events', 'draws'))
        mc = data['mc'][:, None, :2]
        rules, gnn = data['rules'][:, None, :4], data['gnn'][:, :, :4]
    sd_text = f'Shading on the fraction curves shows ±1 SD from {len(draws)} file-bootstrap resamples.'
    mc_groups = (('Primary neutrons', PRIMARY, ''), ('Secondary neutrons', SECONDARY, '///'))
    fig, (spec, fraction) = plt.subplots(
        2, 1, figsize=(9.4, 6.2), sharex=True, gridspec_kw={'height_ratios': [3, 1.05]})
    fig.subplots_adjust(left=.13, right=.97, top=.805, bottom=.20, hspace=.10)
    header(fig, 'MC truth · Neutrons linked to a recorded cell signal', events)
    legend(fig, mc_groups)
    panel(spec, fraction, *distribution(draws, mc, events, edges), edges, mc_groups)
    spec.set_ylabel('Neutrons / (1,000 events · GeV)')
    fraction.set(ylabel='Secondary /\nall neutrons',
                 xlabel='Linked MC neutron kinetic energy (GeV)')
    fig.text(.08, .078, 'Each MC track is counted once per event. First entry and prompt timing are unverified.',
             fontsize=10)
    fig.text(.08, .044, sd_text, fontsize=10)
    save(fig, ledger.parent / 'secondary_neutron_spectrum_mc')

    groups = (('Primary link only', PRIMARY, ''), ('Secondary link only', SECONDARY, '///'),
              ('Both neutron link types', MIXED, '\\\\'), ('No neutron link on 5/6', OTHER, ''))
    fig, axs = plt.subplots(2, 2, figsize=(11.4, 6.7), sharex=True, sharey='row',
                           gridspec_kw={'height_ratios': [3, 1.05]})
    fig.subplots_adjust(left=.115, right=.97, top=.77, bottom=.195, wspace=.095, hspace=.13)
    header(fig, 'Reconstructed energy · Selected candidates by MC neutron link', events)
    legend(fig, groups)
    for j, (counts, title) in enumerate(((rules, 'Rules + time of flight'), (gnn, 'DynamicEdgeConv'))):
        spec, fraction = axs[:, j]
        panel(spec, fraction, *distribution(draws, counts, events, edges), edges, groups)
        for ax in (spec, fraction):
            ax.axvspan(0, .3, facecolor='#eceef1', linewidth=0, zorder=0)
        spec.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=7)
    axs[0, 0].set_ylabel('Candidates / (1,000 events · GeV)')
    axs[1, 0].set_ylabel('Secondary-only /\nall candidates')
    fig.supxlabel(r'Reconstructed kinetic energy, $T_{\mathrm{reco}}$ (GeV)', y=.118, fontsize=11)
    fig.text(.08, .083, r'Common selection $0.3<T_{\mathrm{reco}}<4$ GeV. GNN uses the frozen score cut and raw energy, averaged over three fits.',
             fontsize=10)
    fig.text(.08, .047, 'Groups refer to neutron links on 5/6. Other particle links may coexist. ' + sd_text,
             fontsize=9.5)
    save(fig, ledger.parent / 'secondary_neutron_spectrum_reco')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('ledger', type=Path)
    plot(parser.parse_args().ledger)
