#!/usr/bin/env python3
"""Fightin' Words verb contrasts.

Runs the two contrasts (BG male_lead vs female_lead, BL 攻 vs 受) on the full
corpus and joins each word's point z with its bootstrap CI. A word is robust when 
its whole 95% CI lies beyond +/-1.96.

Run after the bootstrap (see code/run_all.sh):
    python code/analysis/fw_leads.py --variant all_verbs

Writes into output/fightin_words/<variant>/:
    bg_verbs.csv, bl_verbs.csv   words with |z| > 1.96
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fw_core import DEFAULT_VARIANT, Z_THRESHOLD, load_verb_context, out_root


def save_word_list(fp, fw_results, robust_df):
    """Write the |z| > 1.96 words with their bootstrap statistics."""
    ci = robust_df.set_index('word')
    rows = []
    for w, z in fw_results:
        if abs(z) <= Z_THRESHOLD or w not in ci.index:
            continue
        r = ci.loc[w]
        rows.append(dict(word=w, z=z, mean_z=r.mean_z, ci_low=r.ci_low,
                         ci_high=r.ci_high, appearance_rate=r.appearance_rate,
                         robust=bool(r.robust)))
    df = pd.DataFrame(rows)
    df.to_csv(fp, index=False)
    print(f'  {fp.name}: {len(df)} above threshold, {int(df.robust.sum())} robust')


def main():
    """Write the word lists of one variant."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default=DEFAULT_VARIANT)
    args = ap.parse_args()
    out_dir = out_root('results', args.variant)
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_verb_context(args.variant)
    rb = {c: ctx.robust_df[ctx.robust_df.contrast == c] for c in ctx.robust_df.contrast.unique()}

    print('\n=== Word lists ===')
    save_word_list(out_dir / 'bg_verbs.csv', ctx.fw_bg, rb['bg_ml_vs_fl'])
    save_word_list(out_dir / 'bl_verbs.csv', ctx.fw_bl, rb['bl_gong_vs_shou'])

    print(f'\nSaved → {out_dir}')


if __name__ == '__main__':
    main()
