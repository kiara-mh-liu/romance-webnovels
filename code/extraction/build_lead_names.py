#!/usr/bin/env python3
"""Build the names used to find each lead's sentences.

For each lead in data/final_roles.csv, starts from the novel's charmap
(canonical names and aliases from the sampled chapters) and applies three
rules in the order B -> A -> C:

B. Drop pronouns and deictics (PRONOUNS) and every single-character alias.
   Canonical names are kept. Running first keeps pronouns out of the merge
   evidence.

A. Merge a canonical entry into a lead only when each lists the other as an
   alias. One-way claims are rejected, which keeps
   apart characters whose entry absorbed a lead's name and distinct bodies in
   transmigration plots. 

C. Drop lead aliases that are also a name or alias of any other character,
   including the other lead. Only the two leads are matched downstream, so a
   shared title such as 太子 or 将军 would otherwise be attributed to a lead.
   C runs last because a merge's evidence is the other entry's name, which C
   would remove; merged entries count as part of the lead.

Reads  data/final_roles.csv, data/charmaps/<title>_charmap.json
Writes data/lead_names/<title>.json

    python code/extraction/build_lead_names.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import BASE, ROLES_FP  # noqa: E402

CHARMAP_DIR = BASE / 'data' / 'charmaps'
OUTPUT_DIR = BASE / 'data' / 'lead_names'

# Rule B: pronouns and deictics.
PRONOUNS = {
    '他', '她', '它', '我', '你', '您',
    '他们', '她们', '我们', '你们',
    '自己', '对方', '两人', '众人', '大家',
}


def _clean_alias_set(raw) -> set:
    """Normalise a charmap alias list to a set of non-empty stripped strings."""
    if not raw:
        return set()
    return {a.strip() for a in raw if isinstance(a, str) and a.strip()}


def apply_rule_b(alias_sets: dict) -> dict:
    """Drop pronouns/deictics and single-character aliases from every alias set."""
    return {canon: {f for f in aliases if f not in PRONOUNS and len(f) > 1}
            for canon, aliases in alias_sets.items()}


def apply_rule_a(alias_sets: dict, leads: list) -> dict:
    """Mutually-confirmed merge of fragmented canonicals into their lead.

    Returns lead -> set of canonical entries belonging to that lead, always
    including the lead itself.
    """
    return {lead: {lead} | {canon for canon, aliases in alias_sets.items()
                            if canon not in leads and lead in aliases
                            and canon in alias_sets[lead]}
            for lead in leads}


def apply_rule_c(merged: dict, alias_sets: dict, leads: list) -> dict:
    """Drop lead aliases that collide with any other character's name or alias.

    Merged entries belong to the lead; the other lead counts as another
    character. Returns lead -> names.
    """
    owned = set().union(*merged.values())
    other_names = set()
    for canon, aliases in alias_sets.items():
        if canon not in owned:
            other_names |= {canon} | aliases

    # Each lead's names before collision filtering.
    entity = {lead: set().union(*({c} | alias_sets[c] for c in merged[lead]))
              for lead in leads}
    final = {}
    for lead in leads:
        taken = other_names.union(*(entity[o] for o in leads if o != lead))
        # Canonical names (the lead's and merged entries') are always kept.
        final[lead] = merged[lead] | (entity[lead] - taken)
    return final


def build_novel(text_name: str, roles: pd.DataFrame):
    """Build one novel's lead names, or None if a lead has no charmap entry."""
    fp = CHARMAP_DIR / f'{text_name}_charmap.json'
    if not fp.exists():
        return None
    with open(fp, encoding='utf-8') as f:
        charmap = json.load(f)
    leads = [str(r.character).strip() for r in roles.itertuples()]
    if any(lead not in charmap for lead in leads):
        return None

    alias_sets = apply_rule_b({c: _clean_alias_set(e.get('aliases'))
                               for c, e in charmap.items()})
    merged = apply_rule_a(alias_sets, leads)
    final = apply_rule_c(merged, alias_sets, leads)

    payload = {}
    for r in roles.itertuples():
        lead = str(r.character).strip()
        payload[lead] = {
            'role':              None if pd.isna(r.role) else r.role,
            'relationship_role': r.relationship_role,
            'gender':            None if pd.isna(r.gender) else r.gender,
            'genre':             r.genre,
            'merged_from':       sorted(merged[lead] - {lead}),
            'names':             sorted(final[lead]),
        }
    return payload


def main():
    """Build every novel's lead names."""
    roles = pd.read_csv(ROLES_FP)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_written = 0
    for text_name, grp in roles.groupby('text_name'):
        payload = build_novel(text_name, grp)
        if payload is None:
            print(f'[SKIP] {text_name}')
            continue
        with open(OUTPUT_DIR / f'{text_name}.json', 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        n_written += 1
    print(f'Wrote {n_written} novels to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
