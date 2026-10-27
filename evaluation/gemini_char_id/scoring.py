#!/usr/bin/env python3
"""Score Gemini's character identification on the 10 annotated chapters.

Characters are matched on a shared name or alias. Prints character
precision/recall/F1, and, over the matched characters, canonical-name and
gender accuracy and alias precision/recall/F1.

Gemini's output for the chapters is in gemini_output/<batch>/. The two batches,
0302 and 0326, use the two schemas described in
code/preprocessing/build_charmaps.py.

    python evaluation/gemini_char_id/scoring.py
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Annotated placeholder for "no aliases".
ALIAS_PLACEHOLDERS = {'none'}


def load_json(fp):
    """Parse a JSON file."""
    return json.loads(fp.read_text(encoding='utf-8'))


def character(name, gender, aliases):
    """One character in the format used for scoring."""
    return {'name': name, 'gender': gender, 'aliases': set(aliases)}


def parse_annotated(saved):
    """Annotated characters of one chapter; aliases are split on , ， and 、."""
    out = []
    for c in saved:
        name = c['canonical_name'].strip()
        if name:
            aliases = [a.strip() for a in re.split('[,，、]', '、'.join(c.get('aliases', [])))]
            out.append(character(name, c.get('gender', '未知'),
                                 [a for a in aliases if a and a.lower() not in ALIAS_PLACEHOLDERS]))
    return out


def parse_0326(data):
    """Gemini's characters from the 0326 schema."""
    return [character(c['canonical_name'], c.get('gender', '未知'), c.get('aliases', []))
            for c in data.get('characters', [])]


def parse_0302(data):
    """Gemini's characters from the 0302 schema."""
    lookup = {}
    for c in data.get('all_characters', []):
        record = character(c['character_name'], c.get('character_gender', '未知'),
                           c.get('character_aliases', []))
        lookup[record['name']] = record
        for alias in c.get('character_aliases', []):
            lookup.setdefault(alias, record)

    names = sorted({n for s in data.get('sentences', [])
                    for n in s.get('subject', []) + s.get('support', [])})
    characters = []
    for name in names:
        record = lookup.get(name) or character(name, '未知', [])
        if record not in characters:
            characters.append(record)
    return characters


def load_gemini(record):
    """Gemini's characters for one sampled chapter."""
    data = load_json(HERE / 'gemini_output' / record['batch'] / record['title']
                     / f"{record['chapter_idx']}.json")
    return parse_0326(data) if record['batch'] == '0326' else parse_0302(data)


def match_characters(annotated, gemini):
    """Greedy matching on a shared name or alias. Returns the matched pairs."""
    remaining = list(gemini)
    matched = []
    for a in annotated:
        names = {a['name']} | a['aliases']
        found = next((g for g in remaining if names & ({g['name']} | g['aliases'])), None)
        if found is not None:
            matched.append((a, found))
            remaining.remove(found)
    return matched


def prf(tp, fp, fn):
    """Precision, recall and F1."""
    p, r = tp / (tp + fp), tp / (tp + fn)
    return p, r, 2 * p * r / (p + r)


def main():
    """Score every chapter and print the pooled results."""
    annotations = load_json(HERE / 'annotations.json')
    pairs, n_annotated, n_gemini = [], 0, 0
    sample = load_json(HERE / 'sample.json')
    for record in sample:
        annotated = parse_annotated(annotations[str(record['id'])]['chars'])
        gemini = load_gemini(record)
        pairs += match_characters(annotated, gemini)
        n_annotated += len(annotated)
        n_gemini += len(gemini)

    n = len(pairs)
    print(f'Gemini character identification ({len(sample)} chapters, '
          f'{n_annotated} annotated characters)')
    print('  characters      P={:.2f}  R={:.2f}  F1={:.2f}'.format(
        *prf(n, n_gemini - n, n_annotated - n)))
    print(f"  canonical name  accuracy={sum(a['name'] == g['name'] for a, g in pairs) / n:.2f}  (n={n})")
    print(f"  gender          accuracy={sum(a['gender'] == g['gender'] for a, g in pairs) / n:.2f}  (n={n})")
    print('  aliases         P={:.2f}  R={:.2f}  F1={:.2f}'.format(
        *prf(sum(len(a['aliases'] & g['aliases']) for a, g in pairs),
             sum(len(g['aliases'] - a['aliases']) for a, g in pairs),
             sum(len(a['aliases'] - g['aliases']) for a, g in pairs))))


if __name__ == '__main__':
    main()
