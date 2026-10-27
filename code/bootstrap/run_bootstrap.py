#!/usr/bin/env python3
"""Book-level bootstrap of the two Fightin' Words verb contrasts.

Each iteration draws the 190 novels with replacement. Iteration i is
seeded with config/seeds.json[i].

    python code/bootstrap/run_bootstrap.py [n_iters] --variant all_verbs

Reads output/bootstrap/<variant>/counts.npz (prepare_counts.py).
Writes output/bootstrap/<variant>/z_<contrast>.npz: an (n_iters x vocab) z
matrix, NaN where a word is absent from that iteration's contrast vocabulary.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fw_core import DEFAULT_VARIANT, SEEDS_FP, bcl_zscores, out_root

PRIOR = 0.01

# contrast -> (group-1 role, group-2 role); positive z = group 1.
CONTRASTS = {
    'bg_ml_vs_fl':     ('male_lead', 'female_lead'),
    'bl_gong_vs_shou': ('攻', '受'),
}


def contrast_z(c1, c2, prior=PRIOR):
    """FW z over the contrast vocabulary.

    Returns (indices into the stored vocabulary, z-scores).
    """
    mask = (c1 > 0) | (c2 > 0)
    if not mask.any():
        return np.empty(0, dtype=np.int64), np.empty(0)
    idx = np.flatnonzero(mask)
    return idx, bcl_zscores(c1[idx], c2[idx], prior=prior)


def main():
    """Run the bootstrap iterations and save one z matrix per contrast."""
    ap = argparse.ArgumentParser()
    ap.add_argument('n_iters', nargs='?', type=int, default=1000)
    ap.add_argument('--variant', default=DEFAULT_VARIANT)
    args = ap.parse_args()
    n_iters = args.n_iters
    out_dir = out_root('bootstrap', args.variant)
    print(f'variant: {args.variant}')

    npz = np.load(out_dir / 'counts.npz', allow_pickle=True)
    n_books = len(npz['books'])
    vocab = npz['vocab']
    seeds = json.load(open(SEEDS_FP))
    if n_iters > len(seeds):
        sys.exit(f'Only {len(seeds)} seeds available; asked for {n_iters}')
    print(f'{n_iters} iterations, resampling {n_books} books with replacement')

    counts = {r: npz[f'counts_{r}'] for r in ('male_lead', 'female_lead', '攻', '受')}
    Z = {c: np.full((n_iters, len(vocab)), np.nan, dtype=np.float32) for c in CONTRASTS}

    t0 = time.time()
    for it in range(n_iters):
        rng = np.random.default_rng(seeds[it])
        drawn = rng.integers(0, n_books, size=n_books)
        mult = np.bincount(drawn, minlength=n_books).astype(np.float32)

        group = {r: mult @ M for r, M in counts.items()}
        for cname, (r1, r2) in CONTRASTS.items():
            idx, z = contrast_z(group[r1], group[r2])
            Z[cname][it, idx] = z

        if (it + 1) % 100 == 0:
            el = time.time() - t0
            print(f'  {it + 1}/{n_iters}  {el:.0f}s', flush=True)

    for cname, arr in Z.items():
        fp = out_dir / f'z_{cname}.npz'
        np.savez_compressed(fp, z=arr, vocab=vocab, n_iters=n_iters)
        print(f'Saved -> {fp.name}  {arr.shape}')


if __name__ == '__main__':
    main()
