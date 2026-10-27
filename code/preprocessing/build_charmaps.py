#!/usr/bin/env python3
"""Consolidate per-chapter Gemini output into one character map per novel.

Characters are merged by canonical name across a novel's chapters: aliases are
unioned, gender is the most frequent label, and the narrator flag is set if any
chapter sets it.

Two input schemas are read:
  gemini/       {"characters": [{"canonical_name", "aliases", "gender",
                                 "is_first_person_narrator"}]}   (process_texts.py)
  gemini_0302/  {"all_characters": [{"character_name", "character_aliases",
                                     "character_gender"}]}

Reads  $WEBNOVELS_TEXT_DIR/{gemini,gemini_0302}/<title>/<i>.json
Writes data/charmaps/<title>_charmap.json:
       {canonical_name: {"aliases": [...], "gender": str|null,
                         "is_first_person_narrator": bool}}

    python code/preprocessing/build_charmaps.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import BASE, TEXT_DIR  # noqa: E402

OUTPUT_DIR = BASE / 'data' / 'charmaps'


def _iter_characters_0302(data: dict):
    """Yield (name, aliases, gender, is_narrator) from the gemini_0302/ schema."""
    for entry in data.get('all_characters', []):
        yield (entry['character_name'], entry.get('character_aliases', []),
               entry.get('character_gender'), False)


def _iter_characters(data: dict):
    """Yield (name, aliases, gender, is_narrator) from the gemini/ schema."""
    for entry in data.get('characters', []):
        yield (entry['canonical_name'], entry.get('aliases', []),
               entry.get('gender'), entry.get('is_first_person_narrator', False))


# (input directory, parser). gemini/ is read last and takes precedence for a
# novel present in both.
BATCHES = [
    (TEXT_DIR / 'gemini_0302', _iter_characters_0302),
    (TEXT_DIR / 'gemini', _iter_characters),
]


def build_charmap(novel_dir: Path, iter_fn) -> dict:
    """Merge all chapter JSONs in novel_dir into a charmap dict."""
    charmap, gender_counts = {}, {}
    for path in sorted(novel_dir.glob('*.json')):
        try:
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f'  [WARN] Could not read {path.name}: {e}')
            continue
        for name, aliases, gender, is_narrator in iter_fn(data):
            if name not in charmap:
                charmap[name] = {'aliases': set(), 'is_first_person_narrator': False}
                gender_counts[name] = Counter()
            charmap[name]['aliases'].update(aliases)
            if is_narrator:
                charmap[name]['is_first_person_narrator'] = True
            if gender is not None:
                gender_counts[name][gender] += 1

    for name, info in charmap.items():
        counts = gender_counts[name]
        info['gender'] = counts.most_common(1)[0][0] if counts else None
        info['aliases'] = sorted(info['aliases'])
    return charmap


def main():
    """Build and write the charmap of every novel."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for extract_dir, iter_fn in BATCHES:
        if not extract_dir.exists():
            print(f'[SKIP] {extract_dir} does not exist')
            continue
        novels = [d for d in sorted(extract_dir.iterdir())
                  if d.is_dir() and not d.name.startswith('.')]
        print(f'{extract_dir.name}: {len(novels)} novels')
        for novel_dir in novels:
            charmap = build_charmap(novel_dir, iter_fn)
            with open(OUTPUT_DIR / f'{novel_dir.name}_charmap.json', 'w', encoding='utf-8') as f:
                json.dump(charmap, f, ensure_ascii=False, indent=2)
            total += 1
    print(f'Wrote {total} charmaps to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
