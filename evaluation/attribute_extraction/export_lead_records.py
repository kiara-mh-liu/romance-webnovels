#!/usr/bin/env python3
"""Looks up the (lead, verb) pairs the pipeline extracted from each sampled sentence.

Reads  data/{sample_verbs,sample_verbs_leads}.json
       $WEBNOVELS_TEXT_DIR/lead_attributes/<title>_attributes.json
Writes data/lead_records.json: {"<sample>:<id>": [[lead, verb], ...] | null}

    python evaluation/attribute_extraction/export_lead_records.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
from fw_core import TEXT_DIR  # noqa: E402

DATA = Path(__file__).resolve().parent / 'data'
SAMPLES = {'active_verbs': DATA / 'sample_verbs.json',
           'active_verbs_leads': DATA / 'sample_verbs_leads.json'}


def load_novel(title):
    """{(chapter, sentence_idx): [(lead, verb), ...]}, or None if the novel has
    no lead attribute file."""
    fp = TEXT_DIR / 'lead_attributes' / f'{title}_attributes.json'
    if not fp.exists():
        return None
    by_sentence = {}
    for lead, attrs in json.loads(fp.read_text(encoding='utf-8')).items():
        for r in attrs.get('active_verbs', []):
            key = (str(r['chapter']), int(r['sentence_idx']))
            by_sentence.setdefault(key, set()).add((lead, r['word'].strip()))
    return by_sentence


def main():
    """Write the lead records of both samples."""
    out, novels = {}, {}
    for name, fp in SAMPLES.items():
        for s in json.loads(fp.read_text(encoding='utf-8')):
            if s['title'] not in novels:
                novels[s['title']] = load_novel(s['title'])
            by_sentence = novels[s['title']]
            key = (str(s['chapter']), int(s['sentence_idx']))
            out[f"{name}:{s['id']}"] = (None if by_sentence is None
                                        else sorted(by_sentence.get(key, [])))
    fp = DATA / 'lead_records.json'
    fp.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'Wrote {len(out)} sentences -> {fp}')


if __name__ == '__main__':
    main()
