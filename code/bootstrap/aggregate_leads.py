#!/usr/bin/env python3
"""Summarise the bootstrap into per-word CIs and the robust-word table.

All statistics are computed over the iterations in which the word appears;
appearance_rate records how often that was.

    python code/bootstrap/aggregate_leads.py --variant all_verbs

Writes output/bootstrap/<variant>/robust_words.csv
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import DEFAULT_VARIANT, Z_THRESHOLD, out_root
from run_bootstrap import CONTRASTS


def summarise(boot_dir):
    """Per-word bootstrap mean, 95% CI, appearance rate and robust flag, for
    both contrasts."""
    rows = []
    for cname in CONTRASTS:
        npz = np.load(boot_dir / f'z_{cname}.npz', allow_pickle=True)
        Z, vocab = npz['z'], npz['vocab']
        n_iters = int(npz['n_iters'])
        n_present = (~np.isnan(Z)).sum(axis=0)
        keep = n_present > 0

        # Columns for words outside this contrast are all-NaN and dropped by
        # `keep`; silence the warnings they raise.
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mean_z = np.nanmean(Z, axis=0)
            lo = np.nanpercentile(Z, 2.5, axis=0)
            hi = np.nanpercentile(Z, 97.5, axis=0)

        rate = n_present / n_iters
        rows.append(pd.DataFrame({
            'contrast': cname,
            'word': vocab[keep],
            'mean_z': mean_z[keep],
            'ci_low': lo[keep],
            'ci_high': hi[keep],
            'appearance_rate': rate[keep],
        }))

    out = pd.concat(rows, ignore_index=True)
    out['robust'] = (out.ci_low > Z_THRESHOLD) | (out.ci_high < -Z_THRESHOLD)
    return out


def report(summary):
    """Print vocabulary size and robust-word counts per contrast."""
    for c, g in summary.groupby('contrast'):
        naive = (g.mean_z.abs() > Z_THRESHOLD).sum()
        pos = (g.ci_low > Z_THRESHOLD).sum()
        neg = (g.ci_high < -Z_THRESHOLD).sum()
        print(f'  {c:<16} vocab {len(g):>6,} | mean|z|>1.96: {naive:>5} | '
              f'robust: {g.robust.sum():>4} [+{pos} / -{neg}]')


def main():
    """Summarise one variant's bootstrap and write robust_words.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default=DEFAULT_VARIANT)
    args = ap.parse_args()
    boot_dir = out_root('bootstrap', args.variant)
    print(f'variant: {args.variant}  ({boot_dir})')

    summary = summarise(boot_dir)
    report(summary)
    summary.to_csv(boot_dir / 'robust_words.csv', index=False)
    print(f'Wrote {boot_dir / "robust_words.csv"}')


if __name__ == '__main__':
    main()
