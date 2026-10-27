#!/usr/bin/env python3
"""Male-lead verbs that do not map onto gong characters.

Shows verbs that are significant for male leads and occur at least MIN_GENRE_N
times in each genre, split by the gong/shou axis:

  neither  significant for neither gong nor shou   (blue)
  shou     significant for shou                    (orange)
  gong     significant for gong                    (left in the grey background)

Filled markers are robust for male leads; only those are labelled, at the
positions in config/label_positions/ml_neither_quadrant.json.

    python code/figures/plot_ml_neither_quadrant.py

Writes output/figures/interiority_removal/ml_neither_quadrant.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fw_core import BASE, MIN_GENRE_N, Z_THRESHOLD, load_verb_context, out_root
from glosses import GLOSS
import fw_plots

VARIANT = 'interiority_removal'

# Okabe-Ito blue / vermillion.
COLOR_NEITHER = '#0072B2'
COLOR_SHOU = '#D55E00'
GREY = '#b8b5ad'

XLIM = (-4.0, 23.5)
YLIM = (-5.8, 3.4)
FIGSIZE = (8.0, 5.6)
LABEL_FONT = 8.0

LAYOUT_FP = BASE / 'config' / 'label_positions' / 'ml_neither_quadrant.json'

FIG_DPI = 150

ARROW = dict(arrowstyle='-', color='grey', alpha=0.55, lw=0.45,
             shrinkA=3, shrinkB=4)


def select(stats):
    """(neither, shou, gong) rows of the male-lead side, each sorted by z_BG."""
    base = stats[(stats['bg_ml_vs_fl'] > Z_THRESHOLD)
                 & (stats['n_bg'] >= MIN_GENRE_N)
                 & (stats['n_bl'] >= MIN_GENRE_N)]
    by_z = dict(by='bg_ml_vs_fl', ascending=False)
    return (base[base['bl_gong_vs_shou'].abs() < Z_THRESHOLD].sort_values(**by_z),
            base[base['bl_gong_vs_shou'] <= -Z_THRESHOLD].sort_values(**by_z),
            base[base['bl_gong_vs_shou'] >= Z_THRESHOLD].sort_values(**by_z))


def robust_ml(df):
    """Rows that are robust for male leads."""
    return df[df['ci_low_bg'] > Z_THRESHOLD]


def draw_series(ax, df, color, label):
    """Filled = BG-robust, hollow = not."""
    rob = df['ci_low_bg'] > Z_THRESHOLD
    ax.scatter(df.loc[rob, 'bg_ml_vs_fl'], df.loc[rob, 'bl_gong_vs_shou'],
               s=34, color=color, zorder=4, label=label, linewidths=0)
    ax.scatter(df.loc[~rob, 'bg_ml_vs_fl'], df.loc[~rob, 'bl_gong_vs_shou'],
               s=34, facecolors='none', edgecolors=color, linewidths=1.1, zorder=4)


def add_labels(ax, rows, color, positions):
    """Labels at their saved positions, with lines."""
    for r in rows.itertuples():
        ax.annotate(f'{r.word}\n{GLOSS[r.word]}', xy=(r.bg_ml_vs_fl, r.bl_gong_vs_shou),
                    xytext=positions[r.word], textcoords='data', arrowprops=ARROW,
                    fontsize=LABEL_FONT, color=color, ha='center', va='center',
                    linespacing=1.15, zorder=5,
                    bbox=dict(facecolor='white', alpha=0.62, edgecolor='none', pad=0.6))


def build_figure(cross, neither, shou, lab_neither, lab_shou, positions):
    """Draw the quadrant with its two verb series and labels."""
    fw_plots.serif_style()
    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=FIG_DPI)

    shown = set(neither['word']) | set(shou['word'])
    bg = cross[~cross['word'].isin(shown)]
    ax.scatter(bg['bg_ml_vs_fl'], bg['bl_gong_vs_shou'], s=3, color=GREY,
               alpha=0.35, zorder=1, linewidths=0)

    ax.axhspan(-Z_THRESHOLD, Z_THRESHOLD, color=COLOR_NEITHER, alpha=0.05, zorder=0)
    ax.axhline(0, color='black', lw=0.5, zorder=2)
    ax.axvline(0, color='black', lw=0.5, zorder=2)
    ax.axvline(Z_THRESHOLD, color='grey', lw=0.4, ls=':', alpha=0.7, zorder=2)

    draw_series(ax, neither, COLOR_NEITHER, 'neither')
    draw_series(ax, shou, COLOR_SHOU, 'shou')

    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel('BG: Female Lead  ←  →  Male Lead', fontsize=10)
    ax.set_ylabel('BL: Shou  ←  →  Gong', fontsize=10)
    ax.tick_params(labelsize=9)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.set_title('Male lead verbs that do not map onto gong characters', fontsize=11)

    handles = [
        Line2D([], [], marker='o', linestyle='none', markersize=6, color=COLOR_NEITHER,
               label='Not significant for gong or shou  (|z| < 1.96)'),
        Line2D([], [], marker='o', linestyle='none', markersize=6, color=COLOR_SHOU,
               label='Significant for shou  (z ≤ −1.96)'),
        Line2D([], [], marker='o', linestyle='none', markersize=6,
               markerfacecolor='none', markeredgecolor='#52514e', color='none',
               label='Male lead not robust (unlabelled)'),
    ]
    legend = ax.legend(handles=handles, loc='upper center',
                       bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8,
                       frameon=False, columnspacing=1.6, handletextpad=0.4)
    legend.set_zorder(6)

    add_labels(ax, lab_neither, COLOR_NEITHER, positions)
    add_labels(ax, lab_shou, COLOR_SHOU, positions)
    return fig


def main():
    """Select the verbs, draw the figure and save it."""
    fig_dir = out_root('figures', VARIANT)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_verb_context(VARIANT)
    neither, shou, gong = select(ctx.stats)
    for name, d in (('neither', neither), ('shou', shou), ('gong', gong)):
        r = robust_ml(d)
        print(f'{name:7s} significant-ML {len(d):4d}  robust-ML {len(r):4d}'
              f'   {" ".join(r["word"])}')

    # Every male-lead-robust verb in the two drawn series is labelled.
    positions = json.loads(LAYOUT_FP.read_text(encoding='utf-8'))
    fig = build_figure(ctx.cross, neither, shou, robust_ml(neither), robust_ml(shou), positions)
    fig.tight_layout()
    out_fp = fig_dir / 'ml_neither_quadrant.png'
    fig.savefig(out_fp, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out_fp}')


if __name__ == '__main__':
    main()
