#!/usr/bin/env python3
"""Agreement scatter of the BG and BL verb contrasts.

Each verb sits at its point z on the BG female/male-lead axis (x) and the BL
shou/gong axis (y), coloured by z_bg * z_bl and filled where it is robust on
at least one axis. Concordant verbs (significant and same-signed on both axes)
that are robust on both axes are eligible for a label, and the 25 with the largest combined |z| are labelled. Label positions
come from config/label_positions/verb_concordant.json.

    python code/figures/plot_verb_agreement.py

Writes output/figures/interiority_removal/verb_concordant.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fw_core import BASE, load_verb_context, out_root
from glosses import GLOSS
import fw_plots

VARIANT = 'interiority_removal'
LABEL_N = 25
LAYOUT_FP = BASE / 'config' / 'label_positions' / 'verb_concordant.json'


def concordant(salient):
    """Verbs significant and same-signed on both axes."""
    return salient[salient['concordant']]


def main():
    """Draw and save the figure."""
    fig_dir = out_root('figures', VARIANT)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fw_plots.serif_style()

    ctx = load_verb_context(VARIANT)
    robust_bg, robust_bl = ctx.robust['bg_ml_vs_fl'], ctx.robust['bl_gong_vs_shou']

    layout = json.loads(LAYOUT_FP.read_text(encoding='utf-8'))

    fig, ax = plt.subplots(figsize=(12, 9.5))
    fw_plots.plot_agreement(
        ctx.cross, ctx.salient, concordant, LABEL_N,
        'Verbs Coded the Same Way on Both Axes', ax,
        robust_words=robust_bg | robust_bl,
        label_words=robust_bg & robust_bl,
        xlabel='BG: Female Lead ← → Male Lead',
        ylabel='BL: Shou ← → Gong',
        glosses=GLOSS, label_positions=layout,
        label_rule=f'Labeled: top {LABEL_N} by combined |z|, among verbs robust on both axes')
    plt.tight_layout()
    fp = fig_dir / 'verb_concordant.png'
    plt.savefig(fp, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'wrote {fp}')


if __name__ == '__main__':
    main()
