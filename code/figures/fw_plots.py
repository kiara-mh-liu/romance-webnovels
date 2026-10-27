"""Matplotlib helpers for the Fightin' Words agreement scatter.

Word positions are the full-corpus point z on each axis; the bootstrap decides
which points are drawn filled (robust) and which are labelled.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

Z_THRESHOLD = 1.96


def serif_style():
    """Serif Latin text with Han glyphs falling back to Noto Sans CJK SC.

    Matplotlib falls back per glyph only across a font.family list.
    """
    plt.rcParams['font.family'] = ['Liberation Serif', 'DejaVu Serif',
                                   'Noto Sans CJK SC']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams.update({'font.size': 14, 'axes.titlesize': 15,
                         'ytick.labelsize': 13})


def draw_leaders(ax, placed, arrowprops, min_length=5):
    """Leader lines from placed labels to their points.

    `placed` yields (text, x, y). A line is skipped when the point is within
    `min_length` display units of the label's bounding box.
    """
    renderer = ax.figure.canvas.get_renderer()
    lines = []
    # All distances are measured first, since add_patch can move the data limits.
    for text, x, y in placed:
        bb = text.get_window_extent(renderer=renderer)
        tx, ty = ax.transData.transform((x, y))
        distance = max(min(abs(bb.x0 - tx), abs(bb.x1 - tx)),
                       min(abs(bb.y0 - ty), abs(bb.y1 - ty)))
        if distance >= min_length:
            lines.append((text, x, y))
    for text, x, y in lines:
        ax.add_patch(FancyArrowPatch(posA=text.get_position(), posB=(x, y), patchA=text,
                                     transform=ax.transData, **arrowprops))


def plot_agreement(cross_df, salient, label_filter, top_n, title, ax,
                   robust_words, label_words, glosses, label_positions,
                   label_rule, xlabel, ylabel, z_cap=3.0):
    """Scatter of the two contrast axes, coloured by agreement = z_bg * z_bl.

    cross_df      all words, with `bg_ml_vs_fl` / `bl_gong_vs_shou` point z
    salient       the subset with |z| > 1.96 on either axis
    label_filter  callable narrowing `salient` to labelling candidates
    robust_words  words drawn filled; other salient words are drawn hollow
    label_words   words eligible for a text label
    glosses       {word: english}, printed under each label
    label_positions  {word: (x, y)} label centres in data units
    label_rule    legend line describing which points are labelled
    """
    background = cross_df.drop(salient.index)
    ax.scatter(background['bg_ml_vs_fl'], background['bl_gong_vs_shou'],
               alpha=0.1, s=5, color='grey', zorder=1)

    is_rob = salient['word'].isin(robust_words)
    groups = [
        (salient[~is_rob], dict(s=22, alpha=0.45, linewidths=0.8, facecolors='none')),
        (salient[is_rob],  dict(s=30, alpha=0.9)),
    ]

    sc = None
    for sub, kw in groups:
        if sub.empty:
            continue
        kw = dict(kw)
        if 'facecolors' in kw:
            # Hollow markers carry the agreement colour on the edge.
            kw['edgecolors'] = plt.get_cmap('RdYlBu')(
                np.clip(sub['agreement'] / (2 * z_cap) + 0.5, 0, 1))
            ax.scatter(sub['bg_ml_vs_fl'], sub['bl_gong_vs_shou'], zorder=2, **kw)
        else:
            sc = ax.scatter(sub['bg_ml_vs_fl'], sub['bl_gong_vs_shou'],
                            c=sub['agreement'], cmap='RdYlBu', zorder=3,
                            vmin=-z_cap, vmax=z_cap, **kw)
    if sc is not None:
        plt.colorbar(sc, ax=ax, shrink=0.7,
                     label=f'Agreement (blue=shared, red=divergent; ±{z_cap} cap)')

    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    for v in (-Z_THRESHOLD, Z_THRESHOLD):
        ax.axhline(v, color='black', linewidth=0.4, linestyle='--', alpha=0.4)
        ax.axvline(v, color='black', linewidth=0.4, linestyle='--', alpha=0.4)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    key = dict(marker='o', color='none', markeredgecolor='#52514e',
               markersize=8, linestyle='none')
    handles = [
        Line2D([], [], markerfacecolor='#52514e',
               label='Filled: robust on at least one axis '
                     '(whole bootstrap CI clears ±1.96)', **key),
        Line2D([], [], markerfacecolor='none',
               label='Hollow: not robust on either axis '
                     '(CI straddles ±1.96)', **key),
    ]
    handles.append(Line2D([], [], linestyle='none', marker='none', label=label_rule))
    ax.legend(handles=handles, loc='upper left', fontsize=10.5,
              framealpha=0.9, edgecolor='#c3c2b7', borderpad=0.8,
              labelspacing=0.7)

    to_label = label_filter(salient).copy()
    to_label = to_label[to_label['word'].isin(label_words)]
    if to_label.empty:
        return
    extremity = to_label['bg_ml_vs_fl'].abs() + to_label['bl_gong_vs_shou'].abs()
    to_label = to_label.loc[extremity.nlargest(min(top_n, len(to_label))).index]

    arrow = dict(arrowstyle='-', color='grey', alpha=0.5, lw=0.5, shrinkA=5, shrinkB=5)
    texts = [ax.text(*label_positions[w], f'{w}\n{glosses[w]}', ha='center', va='center',
                     fontsize=9, alpha=0.9, linespacing=1.25)
             for w in to_label['word']]
    draw_leaders(ax, zip(texts, to_label['bg_ml_vs_fl'], to_label['bl_gong_vs_shou']), arrow)
