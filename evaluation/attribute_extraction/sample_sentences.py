#!/usr/bin/env python3
"""Draw the 100-sentence evaluation sample for HanLP verb extraction
(50 BG + 50 BL, at most one sentence per novel).

The sentences were drawn from an earlier extraction run that obtained verbs
for every character (instead of just the leads). Running this script now would 
select different sentences, but data/sample_verbs.json contains a record of 
the annotated sentences as reference. 

Writes data/sample_verbs.json:
    [{"id", "title", "genre", "chapter", "sentence_idx",
      "hanlp_records": [{"character", "word"}]}, ...]

    python evaluation/attribute_extraction/sample_sentences.py
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
from fw_core import TEXT_DIR, load_novels  # noqa: E402

PROVENANCE_DIR = TEXT_DIR / 'all_character_attributes'
OUTPUT_FP = Path(__file__).resolve().parent / 'data' / 'sample_verbs.json'
N_PER_GENRE = 50
SEED = 20260708


def load_genres() -> dict:
    """{title: genre} for the BG and BL novels."""
    novels = load_novels()
    return dict(zip(novels['title'], novels['romance_genre']))


def collect_novel_sentences(title: str) -> dict:
    """{(chapter, sentence_idx): [hanlp record, ...]} for one novel's verbs."""
    fp = PROVENANCE_DIR / f'{title}_attributes.json'
    if not fp.exists():
        return {}
    with open(fp, encoding='utf-8') as f:
        data = json.load(f)
    sentences = {}
    for character, attrs in data.items():
        for rec in attrs.get('active_verbs', []):
            key = (rec['chapter'], rec['sentence_idx'])
            sentences.setdefault(key, []).append({'character': character, 'word': rec['word']})
    return sentences


def main():
    """Draw and save the sample."""
    random.seed(SEED)
    genres = load_genres()
    pool = {'bg': {}, 'bl': {}}
    for title, genre in genres.items():
        sentences = collect_novel_sentences(title)
        if sentences:
            pool[genre][title] = sentences

    sample = []
    for genre in ('bg', 'bl'):
        titles = list(pool[genre])
        random.shuffle(titles)
        for title in titles[:N_PER_GENRE]:
            chapter, sentence_idx = random.choice(list(pool[genre][title]))
            sample.append({'title': title, 'genre': genre, 'chapter': chapter,
                           'sentence_idx': sentence_idx,
                           'hanlp_records': pool[genre][title][(chapter, sentence_idx)]})
    random.shuffle(sample)
    sample = [{'id': i, **r} for i, r in enumerate(sample)]

    with open(OUTPUT_FP, 'w', encoding='utf-8') as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
    print(f'Saved {len(sample)} sentences -> {OUTPUT_FP}')


if __name__ == '__main__':
    main()
