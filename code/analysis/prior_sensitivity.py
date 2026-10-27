#!/usr/bin/env python3
"""Sensitivity of the Fightin' Words contrasts to the Dirichlet prior alpha.

The analysis uses a uniform prior alpha = 0.01. This script recomputes both
verb contrasts for alpha in {0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0} and
compares each to the reference: rank correlation of z, overlap of the top-30
words per role, and agreement of the |z| > 1.96 sets.

    python code/analysis/prior_sensitivity.py --variant all_verbs

Reads output/bootstrap/<variant>/counts.npz. Writes
output/fightin_words/<variant>/prior_sensitivity.csv.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fw_core import DEFAULT_VARIANT, Z_THRESHOLD, bcl_zscores, out_root

REFERENCE_PRIOR = 0.01
PRIORS = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]

CONTRASTS = {
    'bg_ml_vs_fl':     ('male_lead', 'female_lead'),
    'bl_gong_vs_shou': ('攻', '受'),
}

TOP_K = 30


def contrast_z(c1, c2, prior):
    """z over the contrast vocabulary (nonzero in either group).

    The vocabulary size enters the prior mass a0 = alpha * |V|.
    """
    idx = np.flatnonzero((c1 > 0) | (c2 > 0))
    return idx, bcl_zscores(c1[idx], c2[idx], prior=prior)


def tails(words, z, k=TOP_K):
    """(top-k words of the first role, top-k of the second) by z."""
    order = np.argsort(z)
    return set(words[order[-k:]]), set(words[order[:k]])


def jaccard(a, b):
    """Jaccard similarity of two sets (1 if both are empty)."""
    return len(a & b) / len(a | b) if (a | b) else 1.0


def main():
    """Compare every prior with the reference and write the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default=DEFAULT_VARIANT)
    args = ap.parse_args()

    npz = np.load(out_root('bootstrap', args.variant) / 'counts.npz', allow_pickle=True)
    n_books = len(npz['books'])
    vocab = npz['vocab']
    counts = {r: npz[f'counts_{r}'] for r in ('male_lead', 'female_lead', '攻', '受')}
    print(f'variant={args.variant}  books={n_books}  reference prior={REFERENCE_PRIOR}\n')

    group = {r: M.sum(axis=0) for r, M in counts.items()}
    rows = []
    for cname, (r1, r2) in CONTRASTS.items():
        c1, c2 = group[r1], group[r2]
        idx, _ = contrast_z(c1, c2, REFERENCE_PRIOR)
        words = vocab[idx]
        print(f'=== {cname} ===  |V|={len(idx):,}  n1={int(c1.sum()):,}  n2={int(c2.sum()):,}')

        z_by_prior = {p: contrast_z(c1, c2, p)[1] for p in PRIORS}
        z_ref = z_by_prior[REFERENCE_PRIOR]
        first_ref, second_ref = tails(words, z_ref)
        sig_ref = set(words[np.abs(z_ref) > Z_THRESHOLD])

        for p in PRIORS:
            z = z_by_prior[p]
            first, second = tails(words, z)
            sig = set(words[np.abs(z) > Z_THRESHOLD])
            row = {
                'contrast': cname, 'prior': p, 'vocab': len(idx),
                'spearman_vs_ref': spearmanr(z_ref, z).statistic,
                'pearson_vs_ref': float(np.corrcoef(z_ref, z)[0, 1]),
                'max_abs_dz': float(np.max(np.abs(z - z_ref))),
                'median_abs_dz': float(np.median(np.abs(z - z_ref))),
                f'top{TOP_K}_first_role_overlap': len(first & first_ref),
                f'top{TOP_K}_second_role_overlap': len(second & second_ref),
                'n_sig': len(sig), 'n_sig_ref': len(sig_ref),
                'sig_jaccard_vs_ref': jaccard(sig, sig_ref),
            }
            rows.append(row)
            print(f'  alpha={p:<6} rho={row["spearman_vs_ref"]:.5f}  '
                  f'top{TOP_K} +{row[f"top{TOP_K}_first_role_overlap"]:>2}/-{row[f"top{TOP_K}_second_role_overlap"]:>2}  '
                  f'|z|>1.96: {len(sig):>5} (J={row["sig_jaccard_vs_ref"]:.3f})')
        print()

    out_dir = out_root('results', args.variant)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / 'prior_sensitivity.csv'
    pd.DataFrame(rows).to_csv(fp, index=False)
    print(f'Wrote -> {fp}')


if __name__ == '__main__':
    main()
