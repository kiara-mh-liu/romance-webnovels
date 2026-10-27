#!/usr/bin/env python3
"""Export text-free verb counts from the extracted lead verbs.

Reads $WEBNOVELS_TEXT_DIR/lead_attributes/<title>_attributes.json (written by
extract_lead_attributes.py, which stores each verb with its source sentence) and writes data/lead_verbs/<title>.json:

    {character: {"active_verbs": {word: count}, "n_sentences": int}}
"""

import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import TEXT_DIR, VERBS_DIR  # noqa: E402

ATTRIBUTES_DIR = TEXT_DIR / 'lead_attributes'


def export_novel(fp):
    """Verb counts and sentence counts per character for one novel."""
    with open(fp, encoding='utf-8') as f:
        attrs = json.load(f)
    out = {}
    for character, profile in attrs.items():
        records = profile['active_verbs']
        sentences = {(r['chapter'], r['sentence_idx']) for r in records}
        verbs = Counter(r['word'] for r in records)
        out[character] = {'active_verbs': dict(sorted(verbs.items())),
                          'n_sentences': len(sentences)}
    return out


def main():
    """Export every novel's verb counts."""
    files = sorted(ATTRIBUTES_DIR.glob('*_attributes.json'))
    if not files:
        sys.exit(f'No attribute files in {ATTRIBUTES_DIR}')
    VERBS_DIR.mkdir(parents=True, exist_ok=True)
    for fp in files:
        title = fp.name[:-len('_attributes.json')]
        with open(VERBS_DIR / f'{title}.json', 'w', encoding='utf-8') as f:
            json.dump(export_novel(fp), f, ensure_ascii=False, indent=1)
    print(f'Wrote {len(files)} files to {VERBS_DIR}')


if __name__ == '__main__':
    main()
