#!/usr/bin/env python3
"""Draw 10 annotated chapters (5 BG + 5 BL) for evaluating Gemini's character
identification, from $WEBNOVELS_TEXT_DIR/gemini/ and gemini_0302/.

Writes sample.json: [{"id", "title", "genre", "chapter_idx", "batch"}, ...]

    python evaluation/gemini_char_id/sample_chapters.py
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
from fw_core import BASE, TEXT_DIR, load_novels  # noqa: E402

CHAPTER_MAP_FP = BASE / 'data' / 'chapter_sample_map.json'
DIR_0302 = TEXT_DIR / 'gemini_0302'
DIR_0326 = TEXT_DIR / 'gemini'
OUTPUT_FP = Path(__file__).parent / 'sample.json'

N_PER_GENRE = 5
SEED = 20260706


def load_genres() -> dict:
    """{title: genre} for the BG and BL novels."""
    novels = load_novels()
    return dict(zip(novels['title'], novels['romance_genre']))


def build_pools() -> dict:
    """Annotated chapters available per genre."""
    genres = load_genres()
    chapter_map = json.load(open(CHAPTER_MAP_FP, encoding='utf-8'))

    pools = {'bg': [], 'bl': []}
    for title, genre in genres.items():
        if title in {p.name for p in DIR_0302.iterdir()}:
            batch = '0302'
            results_dir = DIR_0302 / title
        elif title in {p.name for p in DIR_0326.iterdir()}:
            batch = '0326'
            results_dir = DIR_0326 / title
        else:
            continue

        available = {fp.stem for fp in results_dir.glob('*.json')}
        chapter_ids = [c for c in chapter_map.get(title, []) if c in available]
        for chapter_idx in chapter_ids:
            pools[genre].append({'title': title, 'chapter_idx': chapter_idx, 'batch': batch})

    return pools


def main():
    """Draw and save the sample."""
    random.seed(SEED)
    pools = build_pools()
    print(f'BG pool: {len(pools["bg"])} chapters across '
          f'{len({r["title"] for r in pools["bg"]})} novels')
    print(f'BL pool: {len(pools["bl"])} chapters across '
          f'{len({r["title"] for r in pools["bl"]})} novels')

    sample = []
    for genre in ('bg', 'bl'):
        picks = random.sample(pools[genre], N_PER_GENRE)
        for p in picks:
            sample.append({**p, 'genre': genre})

    random.shuffle(sample)
    for i, rec in enumerate(sample):
        rec['id'] = i

    sample = [{'id': r['id'], 'title': r['title'], 'genre': r['genre'],
               'chapter_idx': r['chapter_idx'], 'batch': r['batch']} for r in sample]

    with open(OUTPUT_FP, 'w', encoding='utf-8') as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
    print(f'\nSaved {len(sample)} chapters -> {OUTPUT_FP}')
    for r in sample:
        print(f'  [{r["genre"]}/{r["batch"]}] {r["title"]} chapter {r["chapter_idx"]}')


if __name__ == '__main__':
    main()
