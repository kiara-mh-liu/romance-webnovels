#!/usr/bin/env python3
"""Diverging bar charts of the most contrastive verbs on each lead axis.

Rows run from the words most associated with the female lead / shou to those most
associated with the male lead / gong.

Bar length is the point z on the full corpus; the whisker is the
95% bootstrap CI. Only robust words are shown.

    python code/figures/plot_lead_contrast_bars.py

Writes output/figures/all_verbs/verb_contrast_bars.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import out_root  # noqa: E402
from glosses import GLOSS  # noqa: E402

TITLE = 'Most Contrastive Verbs by Role — All Verbs'
VARIANT = 'all_verbs'
TOP_N = 10   # words per role

# Warm = female lead / shou, cool = male lead / gong.
COOL = '#8e7cd8'
WARM = '#efa05c'
INK = '#0b0b0b'
SECONDARY = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
BASELINE = '#c3c2b7'

AXES = {
    'bg': dict(file='bg_verbs.csv',
               title='BG · Female Lead  ↔  Male Lead',
               left='Female Lead', right='Male Lead'),
    'bl': dict(file='bl_verbs.csv',
               title='BL · Shou  ↔  Gong',
               left='Shou', right='Gong'),
}


def top_words(axis):
    """The TOP_N most extreme robust words on each side, low z first."""
    df = pd.read_csv(out_root('results', VARIANT) / AXES[axis]['file'])
    df = df[df['robust']]
    picked = pd.concat([df.nsmallest(TOP_N, 'z'), df.nlargest(TOP_N, 'z')])
    return picked.sort_values('z').reset_index(drop=True)


def draw_panel(ax, df, spec, xlim):
    """Draw one genre's bars, CIs and labels."""
    ys = range(len(df))
    colors = [WARM if z < 0 else COOL for z in df['z']]

    ax.barh(ys, df['z'], height=0.62, color=colors, zorder=3)
    ax.errorbar(df['z'], ys,
                xerr=[df['z'] - df['ci_low'], df['ci_high'] - df['z']],
                fmt='none', ecolor=SECONDARY, elinewidth=1.1,
                capsize=2.5, capthick=1.1, alpha=0.75, zorder=4)

    trans = ax.get_yaxis_transform()  # x in axes fraction, y in data units
    for i, row in df.iterrows():
        # The y axis is inverted, so the gloss sits at +offset, below the
        # smaller grey Han label.
        ax.text(-0.012, i - 0.24, row['word'], transform=trans,
                ha='right', va='center', fontsize=15, color=MUTED)
        ax.text(-0.012, i + 0.32, GLOSS[row['word']], transform=trans,
                ha='right', va='center', fontsize=18, color=INK,
                style='italic')
        pad = 0.9 if row['z'] > 0 else -0.9
        ax.text(row['ci_high'] + pad if row['z'] > 0 else row['ci_low'] + pad,
                i, f"{row['z']:.1f}", va='center',
                ha='left' if row['z'] > 0 else 'right',
                fontsize=14, color=SECONDARY)

    # Separator between the two roles.
    ax.axhline(len(df) / 2 - 0.5, color=BASELINE, linewidth=0.8,
               linestyle=(0, (4, 4)), zorder=2)
    ax.axvline(0, color=BASELINE, linewidth=1.0, zorder=5)

    ax.set_xlim(*xlim)
    # Inverted, so the female lead / shou comes first.
    ax.set_ylim(len(df) - 0.2, -0.8)
    ax.set_yticks([])
    ax.tick_params(axis='x', colors=MUTED, labelsize=15, length=0)
    ax.set_xlabel(f"← {spec['left']}      Fightin' Words z      {spec['right']} →",
                  fontsize=17, color=SECONDARY, labelpad=12)
    ax.set_title(spec['title'], fontsize=20, color=INK, pad=16)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(BASELINE)


def main():
    """Draw and save the two-panel figure."""
    # Serif for Latin text, with Han glyphs falling back to Noto Sans CJK SC.
    # Matplotlib (>=3.6) falls back per glyph only across a font.family list.
    plt.rcParams['font.family'] = ['Liberation Serif', 'DejaVu Serif',
                                   'Noto Sans CJK SC']
    plt.rcParams['axes.unicode_minus'] = False

    panels = {ax: top_words(ax) for ax in AXES}
    # One shared x-scale so bar lengths are comparable across the two panels.
    reach = max(max(d['ci_high'].max(), -d['ci_low'].min()) for d in panels.values())
    xlim = (-reach * 1.12, reach * 1.12)

    fig, axes = plt.subplots(1, 2, figsize=(17, 0.72 * 2 * TOP_N + 3.8),
                             facecolor='#fcfcfb')
    for ax, (key, spec) in zip(axes, AXES.items()):
        ax.set_facecolor('#fcfcfb')
        draw_panel(ax, panels[key], spec, xlim)

    fig.legend(handles=[Patch(facecolor=WARM, label='Female Lead / Shou'),
                        Patch(facecolor=COOL, label='Male Lead / Gong')],
               loc='lower center', ncol=2, frameon=False, fontsize=17,
               bbox_to_anchor=(0.5, 0.018))

    fig.suptitle(TITLE, fontsize=24, color=INK, y=0.98)

    # A wide left margin keeps the longest label in frame; bbox_inches='tight'
    # trims the slack. `bottom` sets the gap between the x-axis captions and
    # the legend.
    fig.subplots_adjust(left=0.195, right=0.985, top=0.92, bottom=0.10,
                        wspace=0.30)

    out_dir = out_root('figures', VARIANT)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / 'verb_contrast_bars.png'
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor(),
               bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
