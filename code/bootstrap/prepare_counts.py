#!/usr/bin/env python3
"""Build the per-book verb-count matrices the bootstrap resamples.

    python code/bootstrap/prepare_counts.py --variant all_verbs

Writes output/bootstrap/<variant>/counts.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fw_core import (
    DEFAULT_VARIANT, LEAD_ROLES, get_characters, load_filters, load_metadata,
    load_verb_counts, out_root,
)

ROLE_GENRE = {'male_lead': 'bg', 'female_lead': 'bg', '攻': 'bl', '受': 'bl'}


def main():
    """Build the count matrices of one variant and save counts.npz."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default=DEFAULT_VARIANT,
                    help='all_verbs or interiority_removal')
    args = ap.parse_args()

    excluded = load_filters(args.variant)
    out_dir = out_root('bootstrap', args.variant)
    print(f'variant: {args.variant}  verbs filtered: {len(excluded)}')

    meta = load_metadata()
    books = sorted(meta['text_name'].unique())
    book_idx = {b: i for i, b in enumerate(books)}

    # role -> {book: Counter}
    per_book = {}
    for role in LEAD_ROLES:
        chars = get_characters(meta, genre=ROLE_GENRE[role], relationship_role=role)
        recs = load_verb_counts(chars)
        if len(recs) != len(chars):
            sys.exit(f'{role}: found verb counts for {len(recs)} of {len(chars)} characters')
        per_book[role] = {}
        for rec in recs:
            c = rec['verbs']
            for w in excluded:
                c.pop(w, None)
            per_book[role][rec['text_name']] = c
        total = sum(sum(c.values()) for c in per_book[role].values())
        print(f'  {role:<12} n={len(recs):>3}  verbs={total:,}')

    vocab = sorted({w for role in LEAD_ROLES for c in per_book[role].values() for w in c})
    v_idx = {w: i for i, w in enumerate(vocab)}
    print(f'global vocab {len(vocab):,}')

    payload = {'books': np.array(books, dtype=object),
               'vocab': np.array(vocab, dtype=object)}
    for role in LEAD_ROLES:
        M = np.zeros((len(books), len(vocab)), dtype=np.float32)
        for book, counter in per_book[role].items():
            i = book_idx[book]
            for w, n in counter.items():
                M[i, v_idx[w]] = n
        payload[f'counts_{role}'] = M

    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / 'counts.npz'
    np.savez_compressed(fp, **payload)
    print(f'Saved -> {fp}')


if __name__ == '__main__':
    main()
