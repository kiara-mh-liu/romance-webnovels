#!/usr/bin/env python3
"""Raw usage of the Figure 5 verbs across the four lead roles.

For the "neither" verbs labelled in plot_ml_neither_quadrant.py, tabulates
per-role counts and prints the mean count per verb for BG and BL characters.

    python code/figures/ml_neither_usage.py

Writes output/ml_neither_usage/interiority_removal/ml_neither_usage.csv
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fw_core import load_verb_context, out_root
from glosses import GLOSS
from plot_ml_neither_quadrant import VARIANT, robust_ml, select

# Role key -> column suffix.
ROLE_COLS = {'bg_ml': 'ml', 'bg_fl': 'fl', 'bl_gong': 'gong', 'bl_shou': 'shou'}


def build_table(ctx):
    """Counts of each labelled verb, by role and genre."""
    neither, _, _ = select(ctx.stats)
    rows = robust_ml(neither)
    d = pd.DataFrame({'word': rows['word'].to_numpy(),
                      'z_bg': rows['bg_ml_vs_fl'].to_numpy(),
                      'z_bl': rows['bl_gong_vs_shou'].to_numpy()})
    d['gloss'] = d['word'].map(GLOSS).fillna('')
    for key, sfx in ROLE_COLS.items():
        d[f'n_{sfx}'] = d['word'].map(ctx.counts[key]).fillna(0).astype(int)
    d['n_bg'] = d.n_ml + d.n_fl
    d['n_bl'] = d.n_gong + d.n_shou
    return d.sort_values('z_bg', ascending=False)


def main():
    """Print and save the usage table."""
    out_dir = out_root('results_ml_neither', VARIANT)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = build_table(load_verb_context(VARIANT))
    d.to_csv(out_dir / 'ml_neither_usage.csv', index=False)

    print(f'\n{len(d)} labelled verbs: {" ".join(d.word)}\n')
    print(d.drop(columns=['z_bg', 'z_bl']).to_string(index=False))
    print(f'\nmean count per verb: BG {d.n_bg.mean():.1f}, BL {d.n_bl.mean():.1f} '
          f'(BL - BG = {d.n_bl.mean() - d.n_bg.mean():+.1f})')
    print(f'Saved -> {out_dir / "ml_neither_usage.csv"}')


if __name__ == '__main__':
    main()
