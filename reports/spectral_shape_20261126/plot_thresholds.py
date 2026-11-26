"""Draw the score, width, MC residual and previous contrast across the same grid."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[2] / "HGNDPaper"
sys.path.insert(0, str(PAPER / "scripts"))
from plot_style import METHOD_STYLE, MUTED, REGION, apply_style


def draw_diagnostics(record, score, width, residual):
    rows = record["scan"]
    x = [r["target"] for r in rows]
    color, marker = METHOD_STYLE["gnn"]
    for ax, field in ((score, "score"), (residual, "delta_from_archive_mc")):
        y = np.array([r[field]["value"] for r in rows])
        sd = [r[field]["sd"] for r in rows]
        ax.errorbar(x, y, yerr=sd, color=color, fmt=marker, capsize=3, ms=5,
                    linewidth=1.2, zorder=3, clip_on=False)
    sd_limit = record["shape_score_width_cap"]
    shift_limit = record["shape_abs_mc_residual_cap"]
    width.plot(x, [r["score"]["sd"] for r in rows], color=color, marker=marker, zorder=3)
    score.axhline(record["archive_mc_shape_score"]["value"], color=METHOD_STYLE["mc"][0],
                  ls="-.", label="Archived linked-neutron MC")
    width.axhspan(0, sd_limit, color=REGION, zorder=0)
    width.axhline(sd_limit, color=MUTED, ls=":")
    residual.axhspan(-shift_limit, shift_limit, color=REGION, zorder=0)
    residual.axhline(0, color=MUTED, ls=":")
    width.set_ylim(bottom=0)


def mark_targets(record, axes):
    x = [r["target"] for r in record["scan"]]
    color = METHOD_STYLE["gnn"][0]
    for ax in axes:
        ax.axvline(record["rn_target"], color=MUTED, ls="--", lw=1, zorder=1)
        if record["shape_target"] != record["rn_target"]:
            ax.axvline(record["shape_target"], color=color, ls=":", lw=1, zorder=1)
        ax.set(xlim=(58, 97), xticks=x)


def plot(record):
    apply_style("report")
    fig, ((score, width), (residual, hardness)) = plt.subplots(
        2, 2, figsize=(10.4, 6.2), layout="constrained", sharex=True)
    draw_diagnostics(record, score, width, residual)
    rows = record["scan"]
    color, marker = METHOD_STYLE["gnn"]
    hardness.errorbar([r["target"] for r in rows], [r["original_open_C90_0_percent"]["value"] for r in rows],
                      yerr=[r["original_open_C90_0_percent"]["sd"] for r in rows], color=color,
                      fmt=marker, capsize=3, ms=5, linewidth=1.2, zorder=3, clip_on=False)
    hardness.axhline(0, color=MUTED, ls=":")
    score.legend(loc="upper left", fontsize=10)
    score.set(title="Full-spectrum log-score gap", ylabel=r"$D$ ($10^{-3}$ nat per entry)")
    width.set(title="Statistical width", ylabel=r"Bootstrap SD ($10^{-3}$ nat per entry)")
    residual.set(title="Paired shift from archived MC", ylabel=r"$D-D_{\mathrm{MC}}$ ($10^{-3}$ nat per entry)")
    hardness.set(title="Original open-band hardness", ylabel=r"$C_{90/0}$ (%)")
    mark_targets(record, (score, width, residual, hardness))
    for ax in (residual, hardness):
        ax.set_xlabel("Validation precision target (%)")
    heading = f'Rₙ target {record["rn_target"]}%, full-spectrum target {record["shape_target"]}%'
    fig.suptitle(heading + " · 768,295 development events", fontsize=13)
    fig.savefig(HERE / "threshold_scan.png", dpi=175)
    plt.close(fig)


def plot_slide(record, path):
    apply_style("slides")
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.05))
    fig.subplots_adjust(left=.058, right=.987, bottom=.22, top=.74, wspace=.27)
    draw_diagnostics(record, *axes)
    mark_targets(record, axes)
    for ax, title in zip(axes, (r"Full-spectrum score $D$", r"Bootstrap SD of $D$",
                                r"Paired shift $D-D_{\mathrm{MC}}$"), strict=True):
        ax.set_title(title, pad=5, fontsize=14)
        ax.tick_params(labelsize=11)
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    fig.supxlabel("Validation precision target (%)", y=.035, fontsize=14)
    handles = [Line2D([], [], color=METHOD_STYLE["gnn"][0], ls=":",
                      label=f'{record["shape_target"]}% shape'),
               Line2D([], [], color=MUTED, ls="--", label=f'{record["rn_target"]}% hardness'),
               Line2D([], [], color=METHOD_STYLE["mc"][0], ls="-.", label="Linked-neutron MC")]
    fig.legend(handles=handles, loc="upper center", ncols=3, fontsize=13, columnspacing=1.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--slides-output", type=Path)
    args = parser.parse_args()
    record = json.loads((HERE / "threshold_results.json").read_text())
    if args.slides_output:
        plot_slide(record, args.slides_output)
    else:
        plot(record)
