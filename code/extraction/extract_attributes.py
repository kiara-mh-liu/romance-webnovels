"""Verb-extraction rules over a HanLP dependency parse.

For each character token found in a sentence, records as active verbs:

  - the token's syntactic head, when the token is its nsubj and the head is
    POS-tagged VV/VC/VE (predicative adjectives, VA, are excluded)
  - VV/VC/VE tokens linked to that head by a conj chain and having no subject
    of their own

Each verb is stored with its source sentence:
    {"word": "发现", "sentence": "...", "sentence_idx": 10, "chapter": "0"}

extract_lead_attributes.py applies these rules to the two leads of each novel.
"""

import re
from collections import defaultdict

# CTB POS tags counted as verbs.
VERB_POS = {'VV', 'VC', 'VE'}

# Complete dialogue turns: quoted text ending in sentence-final punctuation.
# Short inline quotes (nicknames, quoted words) are left in place.
_DIALOGUE_PATTERN = re.compile(r'“([^”]*[.!?。！？…—])”')


def _mask_dialogue(text: str) -> str:
    """Replace complete quoted dialogue turns with 【略】."""
    return _DIALOGUE_PATTERN.sub('“【略】”', text)


# ---------------------------------------------------------------------------
# Profile schema
# ---------------------------------------------------------------------------

def _empty_profile():
    """An empty verb profile for one character."""
    return {'active_verbs': []}


def _record(word: str, sentence: str, sentence_idx: int, chapter: str) -> dict:
    """Build a provenance record for one verb occurrence."""
    return {
        'word':         word,
        'sentence':     sentence,
        'sentence_idx': int(sentence_idx),
        'chapter':      chapter,
    }


# ---------------------------------------------------------------------------
# Dependency-parse helpers
# ---------------------------------------------------------------------------

def _match_character(token: str, char_dict: dict):
    """Return canonical name if token matches a character, else None."""
    for canon, aliases in char_dict.items():
        if token == canon or token in aliases:
            return canon
    return None


def _parse_conll(dep) -> list:
    """Convert HanLP CoNLL output to [(head_int, rel_str), ...]."""
    return [(int(str(row).split('\t')[6]), str(row).split('\t')[7]) for row in dep]


def _find_subjects(tokens: list, dep: list, char_dict: dict) -> dict:
    """{token_idx: canonical_name} for character tokens that are an nsubj."""
    subjects = {}
    for i, (_, rel) in enumerate(dep):
        if rel == 'nsubj':
            canon = _match_character(tokens[i], char_dict)
            if canon is not None:
                subjects[i] = canon
    return subjects


# ---------------------------------------------------------------------------
# Verb extractors
# ---------------------------------------------------------------------------

def _extract_subject_verbs(tokens, tags, dep, subjects, sentence, sentence_idx, chapter):
    """
    Extract the verbs that subject characters depend on.

    A head is recorded only when its POS tag is in VERB_POS, but every head is
    registered in subject_verb_map, so _extract_conj_verbs can walk a conj
    chain through a non-verb head to a verb beyond it.

    Returns (updates, subject_verb_map) where:
        updates:          list of (canon, record)
        subject_verb_map: {head_token_idx: canon}
    """
    updates = []
    subject_verb_map = {}
    for subj_idx, canon in subjects.items():
        head_idx = dep[subj_idx][0] - 1
        if head_idx < 0:
            continue
        if tags[head_idx] in VERB_POS:
            updates.append((canon, _record(tokens[head_idx], sentence, sentence_idx, chapter)))
        subject_verb_map[head_idx] = canon
    return updates, subject_verb_map


def _extract_conj_verbs(tokens, tags, dep, subject_verb_map, sentence, sentence_idx, chapter):
    """
    Propagate subject ownership through conjoined verb chains.
    Only propagates when the conjoined verb has no direct subject of its own.

    A clause with any subject of its own (character or not) stops the
    propagation, so verbs_with_own_subject is built from every nsubj and
    nsubjpass relation in the sentence. As in _extract_subject_verbs, only
    VERB_POS tokens are recorded, while the chain is followed through any token.
    """
    updates = []
    verbs_with_own_subject = {head - 1 for head, rel in dep if rel in ('nsubj', 'nsubjpass')}
    conj_map = {i: head - 1 for i, (head, rel) in enumerate(dep) if rel == 'conj'}

    for conj_idx, head_verb_idx in conj_map.items():
        if conj_idx in verbs_with_own_subject:
            continue
        visited = set()
        current = head_verb_idx
        while current in conj_map and current not in visited:
            visited.add(current)
            current = conj_map[current]
        if current in subject_verb_map:
            canon = subject_verb_map[current]
            if tags[conj_idx] in VERB_POS:
                updates.append((canon, _record(tokens[conj_idx], sentence, sentence_idx, chapter)))
            subject_verb_map[conj_idx] = canon

    return updates


# ---------------------------------------------------------------------------
# Sentence-level extraction
# ---------------------------------------------------------------------------

def extract_from_dep(tokens, tags, dep, char_dict, sentence, sentence_idx, chapter) -> dict:
    """
    Extract character verbs from one parsed sentence.

    Args:
        tokens:       HanLP word list (from the dialogue-masked text)
        tags:         HanLP CTB POS tags, aligned with tokens
        dep:          dependency arcs from _parse_conll
        char_dict:    {canonical_name: [alias, ...]}
        sentence:     original, unmasked sentence (stored in the records)
        sentence_idx: row index in the chapter CSV
        chapter:      chapter identifier (CSV stem, e.g. "0")

    Returns:
        {canonical_name: {"active_verbs": [record, ...]}}
    """
    subjects = _find_subjects(tokens, dep, char_dict)
    updates, subject_verb_map = _extract_subject_verbs(
        tokens, tags, dep, subjects, sentence, sentence_idx, chapter)
    updates += _extract_conj_verbs(
        tokens, tags, dep, subject_verb_map, sentence, sentence_idx, chapter)

    result = defaultdict(_empty_profile)
    for canon, rec in updates:
        result[canon]['active_verbs'].append(rec)
    return dict(result)
