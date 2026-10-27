#!/usr/bin/env python3
"""Robust-verb counts with narrative POV held constant

Compares BG male_lead/female_lead on 女主-POV novels against BL 攻/受 on
主受-POV novels.

Fightin' Words z-scores grow with the amount of data, so the BG and BL sides
of each comparison are given the same number of books and verb tokens:

  1. Books. The larger side is cut to a random set of books as large as the
     smaller side. This "pool" stays the same throughout the bootstrap.
  2. Tokens. Each bootstrap iteration draws books from the pool with
     replacement and adds up each role's verb counts. Verb tokens are then
     sampled without replacement down to a shared target for each role.
     The target is 95% of the smallest total seen in a set of trial
     iterations, so that every iteration has enough tokens to reach it.

The result depends on which books are drawn in step 1, so the bootstrap is
repeated for several pools (--pool-draws) and the median number of robust
verbs is reported.

Comparisons:
  primary    bg_female_pov vs bl_shou_pov   POV held constant
  reference  bg_all        vs bl_all        all novels, matched the same way

    python code/analysis/fw_pov_matched.py --variant all_verbs

Reads output/bootstrap/<variant>/counts.npz. Writes
output/fightin_words/<variant>/pov_matched_summary.csv
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

# Pin BLAS to one thread before numpy loads: the pooling step is many small
# matvecs, where thread startup outweighs the work.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fw_core import (
    DEFAULT_VARIANT, Z_THRESHOLD, bcl_zscores, load_metadata, load_pov_tags, out_root,
)

PRIOR = 0.01

# The two roles of each genre, as stored in counts.npz: male lead or gong first,
# female lead or shou second.
SIDES = ('ml_gong', 'fl_shou')
ROLES = {'bg': ('male_lead', 'female_lead'), 'bl': ('攻', '受')}

# corpus -> (genre, POV tags to keep, or None for all novels)
CORPORA = {
    'bg_all':        ('bg', None),
    'bg_female_pov': ('bg', {'女主'}),
    'bl_all':        ('bl', None),
    'bl_shou_pov':   ('bl', {'主受'}),
}

# The position of each comparison seeds its RNG, so keep the order fixed.
COMPARISONS = {
    'primary':   ('bg_female_pov', 'bl_shou_pov'),
    'reference': ('bg_all', 'bl_all'),
}


def build_corpora(variant):
    """Slice counts.npz into the named corpora.

    Returns (corpora, vocab size); corpora[name] holds a (books x vocab) count
    matrix per role.
    """
    fp = out_root('bootstrap', variant) / 'counts.npz'
    if not fp.exists():
        sys.exit(f'{fp} not found; run code/bootstrap/prepare_counts.py --variant {variant}')
    npz = np.load(fp, allow_pickle=True)
    books = np.asarray(npz['books'], dtype=object)
    # float64 keeps the pooling matvec on the BLAS path; the counts are small
    # integers and downsample() rounds them back.
    mats = {r: npz[f'counts_{r}'].astype(np.float64)
            for r in ('male_lead', 'female_lead', '攻', '受')}

    meta = load_metadata()
    genre = meta.drop_duplicates('text_name').set_index('text_name')['genre']
    pov = load_pov_tags()

    out = {}
    for name, (g, tags) in CORPORA.items():
        keep = np.array([genre.get(b) == g and (tags is None or pov.get(b) in tags)
                         for b in books])
        idx = np.flatnonzero(keep)
        out[name] = {side: mats[role][idx] for side, role in zip(SIDES, ROLES[g])}
    return out, len(npz['vocab'])


def downsample(rng, counts, target):
    """Sample `target` tokens without replacement from a count vector.

    Returns (sampled counts, True if the input had fewer than `target` tokens).
    """
    counts = np.rint(counts).astype(np.int64)
    total = int(counts.sum())
    if total <= target:
        return counts, total < target
    nz = np.flatnonzero(counts)
    out = np.zeros_like(counts)
    out[nz] = rng.multivariate_hypergeometric(counts[nz], target)
    return out, False


def fw_z(c1, c2, prior=PRIOR):
    """FW z over the contrast vocabulary (nonzero in either group).

    Returns (indices into vocab, z).
    """
    idx = np.flatnonzero((c1 > 0) | (c2 > 0))
    if idx.size == 0:
        return idx, np.empty(0)
    return idx, bcl_zscores(c1[idx], c2[idx], prior=prior)


def count_robust(Z):
    """Number of robust words.

    NaN marks a word absent from an iteration's contrast vocabulary, so the CI
    is computed over the iterations where the word appears.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo = np.nanpercentile(Z, 2.5, axis=0)
        hi = np.nanpercentile(Z, 97.5, axis=0)
    return int(((lo > Z_THRESHOLD) | (hi < -Z_THRESHOLD)).sum())


def robust_run(rng, c, pool, targets, B, n_vocab):
    """Bootstrap the books of one pool. Returns the (B x vocab) z matrix, or None
    if an iteration has fewer tokens than the target."""
    n_pool = len(pool)
    Z = np.full((B, n_vocab), np.nan, dtype=np.float32)
    for b in range(B):
        mult = np.bincount(rng.integers(0, n_pool, size=n_pool),
                           minlength=n_pool).astype(np.float64)
        pooled = {}
        for k in SIDES:
            pooled[k], short = downsample(rng, mult @ c[k][pool], targets[k])
            if short:
                return None
        idx, z = fw_z(*(pooled[k] for k in SIDES))
        Z[b, idx] = z
    return Z


def pick_targets(corpora, pools, rng, n_pilot=2000, margin=0.95):
    """Token target per role for one comparison.

    Runs `n_pilot` trial iterations in every pool and takes the smallest token
    total seen, times `margin`.
    """
    lo = dict.fromkeys(SIDES, np.inf)
    for per_corpus in pools:
        for name, pool in per_corpus.items():
            c = corpora[name]
            book_tot = {k: c[k][pool].sum(1) for k in SIDES}
            n_pool = len(pool)
            for _ in range(n_pilot):
                mult = np.bincount(rng.integers(0, n_pool, size=n_pool),
                                   minlength=n_pool).astype(np.float64)
                for k in SIDES:
                    lo[k] = min(lo[k], float(book_tot[k] @ mult))
    return {k: int(margin * v) for k, v in lo.items()}


def run_comparison(name, corpora, n_vocab, B, seed, pool_draws):
    """Robust-verb counts per corpus of one comparison, one per pool draw.

    When both corpora have the same number of books, all books are used and a
    single pool is run.
    """
    corpus_names = COMPARISONS[name]
    n_books = {c: len(corpora[c][SIDES[0]]) for c in corpus_names}
    n_pool = min(n_books.values())
    rng = np.random.default_rng([seed, 3, list(COMPARISONS).index(name)])
    draws = 1 if set(n_books.values()) == {n_pool} else pool_draws

    pools = [{c: (rng.choice(n, size=n_pool, replace=False) if n_pool < n else np.arange(n))
              for c, n in n_books.items()}
             for _ in range(draws)]
    targets = pick_targets(corpora, pools, rng)
    counts = {c: [] for c in corpus_names}
    for pool in pools:
        for c in corpus_names:
            Z = robust_run(rng, corpora[c], pool[c], targets, B, n_vocab)
            if Z is None:
                print(f'  [WARN] {c}: token shortfall, draw skipped')
            else:
                counts[c].append(count_robust(Z))
    return counts


def main():
    """Run the matched comparisons and write Table 9."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default=DEFAULT_VARIANT)
    ap.add_argument('--comparison', default='all', choices=['all'] + list(COMPARISONS))
    ap.add_argument('-B', '--boot', type=int, default=1000,
                    help='bootstrap iterations per pool')
    ap.add_argument('--pool-draws', type=int, default=5,
                    help='number of pools to draw')
    ap.add_argument('--seed', type=int, default=20260807)
    args = ap.parse_args()

    out_dir = out_root('results', args.variant)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpora, n_vocab = build_corpora(args.variant)
    names = list(COMPARISONS) if args.comparison == 'all' else [args.comparison]
    rows = []
    for name in names:
        counts = run_comparison(name, corpora, n_vocab, args.boot, args.seed, args.pool_draws)
        bg, bl = (np.median(counts[c]) for c in COMPARISONS[name])
        rows.append({'comparison': name, 'bg_robust': bg, 'bl_robust': bl})
        print(f'{name}: BG {bg:.0f}  BL {bl:.0f}', flush=True)
    fp = out_dir / 'pov_matched_summary.csv'
    pd.DataFrame(rows).to_csv(fp, index=False)
    print(f'Wrote {fp}')


if __name__ == '__main__':
    main()
