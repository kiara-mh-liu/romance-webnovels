#!/usr/bin/env python3
"""Sentences per character, by lead role.

Counts, for each lead, the distinct sentences from which a verb was extracted
(n_sentences in data/lead_verbs/), and reports the total and mean per role.

    python code/analysis/sentences_per_character.py

Writes output/metadata/sentences_per_character.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import BASE, LEAD_ROLES, _load_novel, load_metadata  # noqa: E402

LABELS = {'受': 'Shou', '攻': 'Gong', 'female_lead': 'Female Lead', 'male_lead': 'Male Lead'}


def main():
    """Print and save the total and mean per role."""
    meta = load_metadata()
    meta['n_sentences'] = [_load_novel(r.text_name)[r.character]['n_sentences']
                           for r in meta.itertuples()]
    table = (meta.groupby('relationship_role')['n_sentences']
             .agg(total='sum', mean='mean')
             .reindex(['受', '攻', 'female_lead', 'male_lead']))
    table.index = [LABELS[r] for r in table.index]
    assert set(meta['relationship_role']) == set(LEAD_ROLES)

    out = BASE / 'output' / 'metadata' / 'sentences_per_character.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index_label='role')
    print(table.to_string(formatters={'total': '{:,}'.format, 'mean': '{:,.0f}'.format}))
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
