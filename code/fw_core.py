"""Shared Fightin' Words utilities.

Inputs: per-character verb counts
(data/lead_verbs/, written by export_lead_verbs.py), the role table
(data/final_roles.csv) and the interiority codes
(annotations/annotations.csv).
"""

import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]

# Text-derived intermediates (novels, chapters, sentences, extraction output)
# live outside the repository.
TEXT_DIR = Path(os.environ.get('WEBNOVELS_TEXT_DIR', BASE / 'text_data'))

VERBS_DIR = BASE / 'data' / 'lead_verbs'
ROLES_FP = BASE / 'data' / 'final_roles.csv'
METADATA_FPS = {'bg': BASE / 'data' / 'bg_metadata.csv',
                'bl': BASE / 'data' / 'bl_metadata.csv'}
SEEDS_FP = BASE / 'config' / 'seeds.json'
CODES_FP = BASE / 'annotations' / 'annotations.csv'

Z_THRESHOLD = 1.96
DEFAULT_VARIANT = 'all_verbs'

LEAD_ROLES = ('male_lead', 'female_lead', '攻', '受')

# Role key -> (genre, relationship_role). FW z > 0 is the first group of each
# contrast: male_lead on the BG axis, 攻 on the BL axis.
ROLES = {
    'bg_ml': ('bg', 'male_lead'), 'bg_fl': ('bg', 'female_lead'),
    'bl_gong': ('bl', '攻'), 'bl_shou': ('bl', '受'),
}
AXIS_CONTRAST = {'bg': 'bg_ml_vs_fl', 'bl': 'bl_gong_vs_shou'}

# Minimum occurrences in each genre for a "neither" or shou verb in Figure 5
# (significant for male leads, but not for gong).
MIN_GENRE_N = 100


def out_root(kind: str, variant: str) -> Path:
    """Output directory for one filter variant."""
    roots = {'bootstrap': BASE / 'output' / 'bootstrap',
             'results': BASE / 'output' / 'fightin_words',
             'figures': BASE / 'output' / 'figures',
             'results_ml_neither': BASE / 'output' / 'ml_neither_usage'}
    return roots[kind] / variant


def load_filters(variant: str = DEFAULT_VARIANT) -> set:
    """Verbs removed in a filter variant.

    all_verbs removes nothing. interiority_removal removes the verbs coded as
    not observable from outside, or ambiguous.
    """
    if variant == 'all_verbs':
        return set()
    if variant == 'interiority_removal':
        codes = pd.read_csv(CODES_FP)
        return set(codes.loc[codes.observable_from_outside.isin(['no', 'ambiguous']), 'word'])
    raise ValueError(f'Unknown filter variant {variant!r}')


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_novels():
    """The 198 novels' JJWXC metadata, with a romance_genre column (bg or bl)."""
    return pd.concat([pd.read_csv(fp).assign(romance_genre=genre)
                      for genre, fp in METADATA_FPS.items()], ignore_index=True)


def load_metadata():
    """Role table for the analysis set: two characters per novel."""
    meta = pd.read_csv(ROLES_FP)

    n_novels = meta['text_name'].nunique()
    per_novel = meta.groupby('text_name').size()
    per_role = meta['relationship_role'].value_counts()
    if n_novels != 190 or not (per_novel == 2).all():
        raise AssertionError(f'Expected 190 novels x 2 leads, got {n_novels} novels '
                             f'with sizes {sorted(per_novel.unique())}')
    missing = set(LEAD_ROLES) - set(per_role.index)
    if missing:
        raise AssertionError(f'Missing relationship_role values: {missing}')
    print(f'Metadata: {len(meta)} leads across {n_novels} novels')
    print('  ' + '  '.join(f'{r}={per_role[r]}' for r in LEAD_ROLES))
    return meta


def load_pov_tags():
    """POV tag of each novel: the last field of its JJWXC category.

    The tags were scraped from JJWXC and then manually checked. A few novels
    had wrong POV tags and were fixed in the metadata.
    """
    return load_novels().set_index('title')['category'].str.split('-').str[-1]


def get_characters(df, genre=None, relationship_role=None):
    """(text_name, character) pairs matching the given filters."""
    mask = pd.Series(True, index=df.index)
    for col, val in (('genre', genre), ('relationship_role', relationship_role)):
        if val is not None:
            mask &= df[col] == val
    return list(zip(df.loc[mask, 'text_name'], df.loc[mask, 'character']))


def _load_novel(text_name):
    """Verb-count record of one novel, or None if there is none."""
    fp = VERBS_DIR / f'{text_name}.json'
    if not fp.exists():
        return None
    with open(fp, encoding='utf-8') as f:
        return json.load(f)


def load_verb_counts(characters):
    """One record per character: {'text_name', 'character', 'verbs': Counter}."""
    records = []
    for tn, canon in characters:
        novel = _load_novel(tn)
        if novel is None or canon not in novel:
            continue
        records.append({'text_name': tn, 'character': canon,
                        'verbs': Counter(novel[canon]['active_verbs'])})
    return records


def pooled_verb_counts(characters, exclude=frozenset()):
    """Pooled verb Counter over a list of characters, minus excluded words."""
    total = Counter()
    for rec in load_verb_counts(characters):
        total.update(rec['verbs'])
    for w in exclude:
        total.pop(w, None)
    return total


# ---------------------------------------------------------------------------
# Fightin' Words (Monroe et al. 2008)
# ---------------------------------------------------------------------------

def bcl_custom(l1, l2, features=None, prior=0.01, prior_weight=None, vocab=None):
    """Fightin' Words z-scores, adapted from Hessel's implementation.

    Takes a precomputed count matrix and vocabulary in place of raw text, since
    the original CountVectorizer cannot segment Chinese. Returns (word, z)
    pairs sorted by z. Reference implementation for bcl_zscores.
    """
    counts_mat = features
    vocab_size = counts_mat.shape[1]

    print(f"Vocab size is {vocab_size}")
    priors = np.array([prior] * vocab_size) if isinstance(prior, float) else prior
    if prior_weight:
        priors = priors / np.linalg.norm(priors, ord=1) * prior_weight
        counts_mat = counts_mat / np.linalg.norm(counts_mat, ord=1, axis=1, keepdims=True)

    count_matrix = np.empty([2, vocab_size], dtype=np.float32)
    count_matrix[0, :] = np.sum(counts_mat[l1, :], axis=0)
    count_matrix[1, :] = np.sum(counts_mat[l2, :], axis=0)

    a0 = np.sum(priors)
    n1, n2 = np.sum(count_matrix[0]), np.sum(count_matrix[1])
    print("Comparing language...")

    z_scores = np.empty(vocab_size)
    for i in range(vocab_size):
        term1 = np.log((count_matrix[0, i] + priors[i]) / (n1 + a0 - count_matrix[0, i] - priors[i]))
        term2 = np.log((count_matrix[1, i] + priors[i]) / (n2 + a0 - count_matrix[1, i] - priors[i]))
        delta = term1 - term2
        var = 1.0 / (count_matrix[0, i] + priors[i]) + 1.0 / (count_matrix[1, i] + priors[i])
        z_scores[i] = delta / np.sqrt(var)

    index_to_term = {v: k for v, k in enumerate(vocab)}
    return [(index_to_term[i], z_scores[i]) for i in np.argsort(z_scores)]


def compare_counts(counts_1, counts_2):
    """Fightin' Words on two word Counters; returns (word, z) sorted by z."""
    vocab = sorted(set(counts_1) | set(counts_2))
    X = np.array([[counts_1.get(w, 0) for w in vocab],
                  [counts_2.get(w, 0) for w in vocab]])
    return bcl_custom(l1=[0], l2=[1], features=X, vocab=vocab)


def bcl_zscores(counts_1, counts_2, prior=0.01):
    """Vectorized bcl_custom over two aligned count vectors.

    Counts are cast to float64 so the result matches bcl_custom, whose scalar
    loop promotes to float64. Returns z-scores aligned with the input vectors.
    """
    c1 = np.asarray(counts_1, dtype=np.float64)
    c2 = np.asarray(counts_2, dtype=np.float64)
    priors = np.full(c1.shape, prior, dtype=np.float64)

    a0 = priors.sum()
    n1, n2 = c1.sum(), c2.sum()

    term1 = np.log((c1 + priors) / (n1 + a0 - c1 - priors))
    term2 = np.log((c2 + priors) / (n2 + a0 - c2 - priors))
    var = 1.0 / (c1 + priors) + 1.0 / (c2 + priors)
    return (term1 - term2) / np.sqrt(var)


# ---------------------------------------------------------------------------
# Cross-genre helpers
# ---------------------------------------------------------------------------

def build_cross_df(fw_bg, fw_bl):
    """Per-word z on both axes; a word absent from one axis gets z = 0 there.

    Rows are sorted by word so figure label layouts are deterministic.
    """
    all_words = sorted(set(fw_bg) | set(fw_bl))
    return pd.DataFrame([
        {'word': w,
         'bg_ml_vs_fl':     fw_bg.get(w, 0),
         'bl_gong_vs_shou': fw_bl.get(w, 0)}
        for w in all_words
    ])


def make_salient(cross_df, z_threshold=Z_THRESHOLD):
    """Words significant on at least one axis, with agreement = z_bg * z_bl.

    `concordant` marks words significant and same-signed on both axes.
    """
    bg_sig = cross_df['bg_ml_vs_fl'].abs() > z_threshold
    bl_sig = cross_df['bl_gong_vs_shou'].abs() > z_threshold
    salient = cross_df[bg_sig | bl_sig].copy()
    salient['agreement'] = salient['bg_ml_vs_fl'] * salient['bl_gong_vs_shou']
    salient['concordant'] = bg_sig & bl_sig & (salient['agreement'] > 0)
    return salient


def load_robust_words(bootstrap_dir):
    """robust_words.csv -> (DataFrame, {contrast: set of robust words})."""
    fp = Path(bootstrap_dir) / 'robust_words.csv'
    if not fp.exists():
        raise FileNotFoundError(f'{fp} not found; run the bootstrap first (code/run_all.sh)')
    df = pd.read_csv(fp)
    robust = {c: set(g.loc[g['robust'], 'word']) for c, g in df.groupby('contrast')}
    return df, robust


def build_stats(cross, robust_df, counts):
    """One row per word: both axes' z and bootstrap CI, plus per-role counts."""
    d = cross.copy()
    for axis, contrast in AXIS_CONTRAST.items():
        sub = robust_df[robust_df.contrast == contrast].set_index('word')
        for col in ('ci_low', 'ci_high'):
            d[f'{col}_{axis}'] = d['word'].map(sub[col])
    for key, col in (('bg_ml', 'n_bg_ml'), ('bg_fl', 'n_bg_fl'),
                     ('bl_gong', 'n_gong'), ('bl_shou', 'n_shou')):
        d[col] = d['word'].map(counts[key]).fillna(0).astype(int)
    d['n_bl'] = d['n_gong'] + d['n_shou']
    d['n_bg'] = d['n_bg_ml'] + d['n_bg_fl']
    return d


def load_verb_context(variant):
    """Filtered verb counts, both FW contrasts and the bootstrap results.

    Returns a SimpleNamespace with:
      counts        role key -> Counter of filtered verb tokens
      cross         per-word z on both axes
      salient       make_salient(cross)
      robust_df     the bootstrap's robust_words.csv
      robust        contrast -> set of robust words
      stats         build_stats(...)
    """
    excluded = load_filters(variant)
    robust_df, robust = load_robust_words(out_root('bootstrap', variant))
    meta = load_metadata()
    counts = {k: pooled_verb_counts(get_characters(meta, genre=g, relationship_role=r),
                                    exclude=excluded)
              for k, (g, r) in ROLES.items()}

    fw_bg = compare_counts(counts['bg_ml'], counts['bg_fl'])
    fw_bl = compare_counts(counts['bl_gong'], counts['bl_shou'])
    cross = build_cross_df(dict(fw_bg), dict(fw_bl))
    return SimpleNamespace(
        counts=counts,
        fw_bg=fw_bg, fw_bl=fw_bl,
        cross=cross,
        salient=make_salient(cross),
        robust_df=robust_df,
        robust=robust,
        stats=build_stats(cross, robust_df, counts),
    )
