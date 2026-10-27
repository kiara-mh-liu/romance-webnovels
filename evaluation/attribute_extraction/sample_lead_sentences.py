#!/usr/bin/env python3
"""Draw the lead-stratified supplement to the verb-extraction sample.

Tops the annotated random sample (sample_sentences.py) up to 30 sentences per
lead role. One qualifying sentence is drawn per novel.

The pool is the same all-character extraction as in sample_sentences.py;
data/sample_verbs_leads.json is the record of the sentences used.

Writes data/sample_verbs_leads.json, with ids from 1000 and the target role
and character of each sentence.

    python evaluation/attribute_extraction/sample_lead_sentences.py
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import hanlp
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'code'))
sys.path.insert(0, str(HERE.parents[1] / 'code' / 'extraction'))
from extract_attributes import _mask_dialogue, _parse_conll, extract_from_dep  # noqa: E402
from fw_core import BASE, LEAD_ROLES, ROLES_FP, TEXT_DIR  # noqa: E402
from sample_sentences import collect_novel_sentences, load_genres  # noqa: E402

DATA = HERE / 'data'
OUTPUT_FP = DATA / 'sample_verbs_leads.json'
N_TARGET = 30
ID_START = 1000
SEED = 20261110


def load_lead_roles():
    """{(title, character): role} for every lead."""
    df = pd.read_csv(ROLES_FP)
    return {(r.text_name, r.character): r.relationship_role for r in df.itertuples()}


def load_char_dict(title):
    """{canonical: [alias, ...]} for every character in the novel's charmap."""
    fp = BASE / 'data' / 'charmaps' / f'{title}_charmap.json'
    charmap = json.loads(fp.read_text(encoding='utf-8'))
    return {canon: entry.get('aliases', []) for canon, entry in charmap.items()}


def load_sentence(title, chapter, sentence_idx):
    """Text of one sentence."""
    fp = TEXT_DIR / 'sentences' / f'{title}_sentences' / f'{chapter}.csv'
    return pd.read_csv(fp, index_col=0).loc[sentence_idx, 'sentence']


def existing_counts(roles):
    """(annotated sentences per role, sentence keys used) in the random sample."""
    annotations = json.loads((DATA / 'annotations.json').read_text(encoding='utf-8'))
    sample = json.loads((DATA / 'sample_verbs.json').read_text(encoding='utf-8'))
    counts, used = Counter(), set()
    for s in sample:
        used.add((s['title'], str(s['chapter']), int(s['sentence_idx'])))
        if f"active_verbs:{s['id']}" in annotations:
            found = {roles.get((s['title'], r['character'])) for r in s['hanlp_records']}
            counts.update(found - {None})
    return counts, used


def parse_records(models, title, chapter, sentence_idx):
    """HanLP's (character, verb) records for one sentence."""
    tok, pos, dep = models
    sentence = load_sentence(title, chapter, sentence_idx)
    masked = _mask_dialogue(sentence)
    if not masked.strip():
        return []
    tokens = tok(masked)
    result = extract_from_dep(tokens, pos(tokens), _parse_conll(dep(tokens)),
                              load_char_dict(title), sentence, sentence_idx, chapter)
    return [{'character': c, 'word': item['word']}
            for c, feats in result.items() for item in feats['active_verbs']]


def draw_role(role, n, roles, genres, used, models):
    """Draw up to n sentences for one role, at most one per novel."""
    leads = [(t, c) for (t, c), r in roles.items() if r == role and t in genres]
    random.shuffle(leads)
    picks = []
    for title, character in leads:
        if len(picks) >= n:
            break
        pool = collect_novel_sentences(title)
        keys = [k for k, records in pool.items()
                if (title, str(k[0]), int(k[1])) not in used
                and any(r['character'] == character for r in records)]
        if not keys:
            continue
        chapter, sentence_idx = random.choice(sorted(keys))
        records = parse_records(models, title, chapter, sentence_idx)
        if not any(r['character'] == character for r in records):
            continue
        used.add((title, str(chapter), int(sentence_idx)))
        picks.append({'title': title, 'genre': genres[title], 'chapter': chapter,
                      'sentence_idx': sentence_idx, 'hanlp_records': records,
                      'target_role': role, 'target_character': character})
    return picks


def main():
    """Draw the shortfall of every role and save the shuffled sample."""
    random.seed(SEED)
    models = (hanlp.load(hanlp.pretrained.tok.COARSE_ELECTRA_SMALL_ZH),
              hanlp.load(hanlp.pretrained.pos.CTB9_POS_ELECTRA_SMALL),
              hanlp.load(hanlp.pretrained.dep.CTB9_UDC_ELECTRA_SMALL))
    genres, roles = load_genres(), load_lead_roles()
    counts, used = existing_counts(roles)

    sample = []
    for role in LEAD_ROLES:
        sample += draw_role(role, max(0, N_TARGET - counts[role]), roles, genres, used, models)
    random.shuffle(sample)
    sample = [{'id': ID_START + i, **s} for i, s in enumerate(sample)]
    with open(OUTPUT_FP, 'w', encoding='utf-8') as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
    print(f'Saved {len(sample)} sentences -> {OUTPUT_FP}')


if __name__ == '__main__':
    main()
