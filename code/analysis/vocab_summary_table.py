#!/usr/bin/env python3
"""Vocabulary and overlap tables.

  all_verbs/vocab_summary   verb tokens, vocabulary size, and significant
      and robust words per genre. Table 6; the CSV also has the share of
      significant words that are robust (Section 6.3).
  all_verbs/role_overlap    overlap of each BL role's words with each BG role's,
      at both levels. Table 7.
  interiority_removal/role_overlap_before_after    robust overlaps before and
      after removing interiority verbs. Table 8.

Run after the bootstrap of both filter variants:
    python code/analysis/vocab_summary_table.py

Reads output/bootstrap/<variant>/{counts.npz,robust_words.csv}. Writes a .csv
file per table into output/fightin_words/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import Z_THRESHOLD, bcl_zscores, out_root  # noqa: E402

BEFORE, AFTER = 'all_verbs', 'interiority_removal'

# (genre, first role, second role, robust_words contrast); z > 0 is the first role.
CONTRASTS = [('BG', 'male_lead', 'female_lead', 'bg_ml_vs_fl'),
             ('BL', '攻', '受', 'bl_gong_vs_shou')]
LABELS = {'male_lead': 'Male Lead', 'female_lead': 'Female Lead', '攻': 'Gong', '受': 'Shou'}
LEVELS = ('Significant', 'Robust')


def load_variant(variant):
    """(vocab summary, {(level, role): words}) for one variant."""
    npz = np.load(out_root('bootstrap', variant) / 'counts.npz', allow_pickle=True)
    vocab = np.asarray(npz['vocab'], dtype=object)
    robust = pd.read_csv(out_root('bootstrap', variant) / 'robust_words.csv')

    rows, words = [], {}
    for genre, role_1, role_2, contrast in CONTRASTS:
        counts_1 = npz[f'counts_{role_1}'].sum(axis=0)
        counts_2 = npz[f'counts_{role_2}'].sum(axis=0)
        present = (counts_1 + counts_2) > 0
        z = pd.Series(bcl_zscores(counts_1[present], counts_2[present]), index=vocab[present])
        g = robust[robust.contrast == contrast]
        robust_words = set(g.loc[g.robust, 'word'])

        # The sign of the point z assigns a word to its role.
        words['Significant', role_1] = set(z.index[z > Z_THRESHOLD])
        words['Significant', role_2] = set(z.index[z < -Z_THRESHOLD])
        for role in (role_1, role_2):
            words['Robust', role] = robust_words & words['Significant', role]

        n_sig = len(words['Significant', role_1]) + len(words['Significant', role_2])
        rows.append({'genre': genre, 'tokens': int(counts_1.sum() + counts_2.sum()),
                     'vocab': int(present.sum()),
                     'significant': n_sig, 'robust': len(robust_words),
                     'pct_robust': 100 * len(robust_words) / present.sum(),
                     'pct_robust_of_significant': 100 * len(robust_words) / n_sig})
    return pd.DataFrame(rows), words


def overlap_row(words, level, bl_role, bg_role):
    """Sizes and overlap of one BL role's and one BG role's word sets."""
    a, b = words[level, bl_role], words[level, bg_role]
    return {'pairing': f'{LABELS[bl_role]} ∩ {LABELS[bg_role]}', 'n_bl': len(a), 'n_bg': len(b),
            'overlap': len(a & b), 'pct_of_bl': 100 * len(a & b) / len(a)}


def write_table(variant, name, df):
    """Write a table as CSV and print it."""
    out_dir = out_root('results', variant)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f'{name}.csv', index=False)
    print(f'\n{name}\n{df.to_string(index=False, float_format="{:.2f}".format)}')


def main():
    """Compute and write the three tables."""
    summary, before = load_variant(BEFORE)
    _, after = load_variant(AFTER)
    write_table(BEFORE, 'vocab_summary', summary)
    write_table(BEFORE, 'role_overlap', pd.DataFrame(
        [{'level': level, **overlap_row(before, level, bl, bg)}
         for level in LEVELS for bl in ('攻', '受') for bg in ('male_lead', 'female_lead')]))
    write_table(AFTER, 'role_overlap_before_after', pd.DataFrame(
        [{'stage': stage, **overlap_row(words, 'Robust', bl, bg)}
         for stage, words in (('Before removal', before), ('After removal', after))
         for bl, bg in (('攻', 'male_lead'), ('受', 'female_lead'))]))


if __name__ == '__main__':
    main()
