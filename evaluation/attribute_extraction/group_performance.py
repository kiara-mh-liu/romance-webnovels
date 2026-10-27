#!/usr/bin/env python3
"""Precision and recall of verb attribution, overall and by genre and lead role.

Scores the pipeline's (lead, verb) pairs against the manual annotations by set
overlap on the sentences where the pipeline output at least one lead verb.

  precision   over all predicted pairs
  recall      over the annotated pairs of leads that have at least one
              predicted verb in the sentence

Confidence intervals come from 1,000 bootstrap resamples of sentences.

Reads  data/{annotations,sample_verbs,sample_verbs_leads,lead_records}.json
       data/lead_names/ (repository root; lead roles and genre)
Writes output/attribute_extraction/group_performance.csv

    python evaluation/attribute_extraction/group_performance.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
NAMES_DIR = ROOT / 'data' / 'lead_names'
OUT_FP = ROOT / 'output' / 'attribute_extraction' / 'group_performance.csv'

SAMPLES = {'active_verbs': DATA / 'sample_verbs.json',
           'active_verbs_leads': DATA / 'sample_verbs_leads.json'}
N_BOOT = 1000
SEED = 20261110

# (label, column, value)
GROUPS = [('Overall', None, None),
          ('BG', 'genre', 'bg'), ('BL', 'genre', 'bl'),
          ('Male lead', 'role', 'male_lead'), ('Female lead', 'role', 'female_lead'),
          ('Gong', 'role', '攻'), ('Shou', 'role', '受')]
DIFFERENCES = [('BG', 'BL'), ('Male lead', 'Female lead'), ('Gong', 'Shou')]

# Exclude character-identification errors, as we're not evaluating them at this step.
EXCLUDE = {
    'active_verbs_leads:1037',   # 爱豆 ("idol") matched as 霍希
    'active_verbs_leads:1061',   # 侍卫 ("guards") matched as 薛远
}


def load_json(fp):
    """Parse a JSON file."""
    return json.loads(fp.read_text(encoding='utf-8'))


def build_pairs():
    """One row per predicted or annotated pair, with its group labels and
    whether the other side has the same pair."""
    annotations = load_json(DATA / 'annotations.json')
    lead_records = load_json(DATA / 'lead_records.json')
    rows = []
    for name, fp in SAMPLES.items():
        for s in load_json(fp):
            key = f"{name}:{s['id']}"
            if key not in annotations or key in EXCLUDE or not lead_records[key]:
                continue
            leads = load_json(NAMES_DIR / f"{s['title']}.json")
            pred = {tuple(p) for p in lead_records[key]}
            recognized = {lead for lead, _ in pred}
            # Annotations may use the name of an entry merged into the lead.
            to_lead = {n: lead for lead, e in leads.items()
                       for n in [lead, *e.get('merged_from', [])]}
            gold = {(to_lead[r['character'].strip()], r['word'].strip())
                    for r in annotations[key]['records']
                    if r['word'].strip()
                    and to_lead.get(r['character'].strip()) in recognized}
            for kind, pairs, other in (('pred', pred, gold), ('gold', gold, pred)):
                for lead, verb in pairs:
                    rows.append({'sentence': key, 'kind': kind,
                                 'genre': leads[lead]['genre'],
                                 'role': leads[lead]['relationship_role'],
                                 'ok': int((lead, verb) in other)})
    return pd.DataFrame(rows)


def sentence_matrices(pairs):
    """Per-sentence x group counts of correct and total pairs, for predictions
    (p_ok, p_n) and annotations (g_ok, g_n)."""
    index = {s: i for i, s in enumerate(sorted(pairs.sentence.unique()))}
    mats = {k: np.zeros((len(index), len(GROUPS))) for k in ('p_ok', 'p_n', 'g_ok', 'g_n')}
    for j, (_, col, val) in enumerate(GROUPS):
        sub = pairs if col is None else pairs[pairs[col] == val]
        for kind, prefix in (('pred', 'p'), ('gold', 'g')):
            agg = sub[sub.kind == kind].groupby('sentence').ok.agg(['sum', 'count'])
            rows = [index[s] for s in agg.index]
            mats[f'{prefix}_ok'][rows, j] = agg['sum'].values
            mats[f'{prefix}_n'][rows, j] = agg['count'].values
    return mats


def rates(mats, weights):
    """(precision, recall) per group, weighting each sentence."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return ((weights @ mats['p_ok']) / (weights @ mats['p_n']),
                (weights @ mats['g_ok']) / (weights @ mats['g_n']))


def interval(samples):
    """95% percentile interval over the bootstrap resamples."""
    return np.nanpercentile(samples, [2.5, 97.5], axis=0)


def bootstrap_table(pairs):
    """Point estimates and 95% CIs for every group and between-group difference."""
    mats = sentence_matrices(pairs)
    n = len(mats['p_n'])
    point = rates(mats, np.ones(n))
    rng = np.random.default_rng(SEED)
    draws = [rates(mats, np.bincount(rng.integers(0, n, n), minlength=n))
             for _ in range(N_BOOT)]
    boot = [np.array([d[k] for d in draws]) for k in (0, 1)]

    rows = []
    for j, (label, _, _) in enumerate(GROUPS):
        row = {'group': label, 'sentences': int((mats['p_n'][:, j] > 0).sum())}
        for k, metric in enumerate(('precision', 'recall')):
            lo, hi = interval(boot[k][:, j])
            row.update({metric: point[k][j], f'{metric}_lo': lo, f'{metric}_hi': hi})
        rows.append(row)

    labels = [g[0] for g in GROUPS]
    for a, b in DIFFERENCES:
        ia, ib = labels.index(a), labels.index(b)
        row = {'group': f'{a} - {b}'}
        for k, metric in enumerate(('precision', 'recall')):
            lo, hi = interval(boot[k][:, ia] - boot[k][:, ib])
            row.update({metric: point[k][ia] - point[k][ib],
                        f'{metric}_lo': lo, f'{metric}_hi': hi})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    """Print the table, with the overall F1, and save it."""
    table = bootstrap_table(build_pairs())
    p, r, n = table.loc[0, ['precision', 'recall', 'sentences']]
    print(f'HanLP verb attribution ({n:.0f} sentences): '
          f'P={p:.2f}  R={r:.2f}  F1={2 * p * r / (p + r):.2f}')
    print(table.to_string(index=False, float_format='{:.2f}'.format, na_rep=''))
    OUT_FP.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_FP, index=False)
    print(f'Wrote {OUT_FP}')


if __name__ == '__main__':
    main()
