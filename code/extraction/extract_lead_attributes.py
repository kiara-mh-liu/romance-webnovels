#!/usr/bin/env python3
"""Extract the two leads' verbs from every chapter of each novel.

Uses the extraction rules in extract_attributes.py.

  - Pure-dialogue sentences (has_nonquote == 0) are skipped and quoted spans
    are masked with 【略】 before parsing.
  - A sentence is parsed only if its masked text contains a lead's name
    as a substring. Attribution then requires an exact token match.
  - Each novel's lead names are added to the tokenizer (dict_combine) so
    that names stay single tokens.
  - HanLP runs in batches of BATCH_SIZE sentences.

Reads  $WEBNOVELS_TEXT_DIR/sentences/<title>_sentences/*.csv
       data/lead_names/<title>.json
Writes $WEBNOVELS_TEXT_DIR/lead_attributes/<title>_attributes.json
Each verb record keeps its source sentence, so these outputs stay outside the
repository; export_lead_verbs.py reduces them to the shipped verb counts.

    python code/extraction/extract_lead_attributes.py <title> [<title> ...]

Running several novels per call amortises model loading.
"""

import json
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import hanlp
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extract_attributes import (  # noqa: E402
    _empty_profile,
    _mask_dialogue,
    _parse_conll,
    extract_from_dep,
)

from fw_core import BASE, TEXT_DIR  # noqa: E402

SENTENCE_DIR  = TEXT_DIR / 'sentences'
NAMES_DIR     = BASE / 'data' / 'lead_names'
OUTPUT_DIR    = TEXT_DIR / 'lead_attributes'

# Add each novel's lead names to the tokenizer. dict_combine merges adjacent tokens that form a listed
# entry and leaves the rest of the segmentation unchanged. Reset for
# every novel.
USE_TOKENIZER_DICT = True

# Sentences per HanLP call, and sentences held in memory per parse group.
BATCH_SIZE = 128
GROUP_SIZE = 2048


def load_leads(text_name: str) -> tuple:
    """Return (char_dict, all_names): {canonical: [name, ...]} for
    attribution, and the flat set of names used to prefilter sentences."""
    fp = NAMES_DIR / f'{text_name}.json'
    if not fp.exists():
        raise FileNotFoundError(f'No lead-name file: {fp}')
    with open(fp, encoding='utf-8') as f:
        payload = json.load(f)
    char_dict = {canon: list(entry['names']) for canon, entry in payload.items()}
    all_names = {n for names in char_dict.values() for n in names}
    return char_dict, all_names


def collect_sentences(text_name: str, all_names: set) -> list:
    """Sentences whose dialogue-masked text mentions a lead.

    Returns (records, n_total). Each record holds the original sentence and
    the masked text that is parsed.
    """
    chapters_dir = SENTENCE_DIR / f'{text_name}_sentences'
    if not chapters_dir.exists():
        raise FileNotFoundError(f'Sentence directory not found: {chapters_dir}')

    kept, n_total = [], 0
    for csv_path in sorted(chapters_dir.glob('*.csv')):
        chapter = csv_path.stem
        try:
            df = pd.read_csv(csv_path)
            subset = df[df['has_nonquote'] == 1].dropna(subset=['sentence'])
        except Exception as e:
            print(f'  [WARN] Could not read {csv_path.name}: {e}')
            continue
        for sentence_idx, sentence_text, has_quote in zip(
                subset.index.tolist(), subset['sentence'].tolist(),
                subset['has_quote'].tolist()):
            n_total += 1
            parse_text = _mask_dialogue(sentence_text) if has_quote == 1 else sentence_text
            if not parse_text.strip():
                continue
            if not any(n in parse_text for n in all_names):
                continue
            kept.append({
                'chapter':      chapter,
                'sentence_idx': int(sentence_idx),
                'sentence':     sentence_text,
                'parse_text':   parse_text,
            })
    return kept, n_total


def process_novel(text_name: str, tok, pos, dep) -> tuple:
    """Prefilter, batch-parse and extract one novel. Returns (profile, stats)."""
    char_dict, all_names = load_leads(text_name)
    if USE_TOKENIZER_DICT:
        tok.dict_combine = set(all_names)
    kept, n_total = collect_sentences(text_name, all_names)

    corpus = defaultdict(_empty_profile)
    n_parsed = n_failed = 0

    for start in range(0, len(kept), GROUP_SIZE):
        group = kept[start:start + GROUP_SIZE]
        texts = [g['parse_text'] for g in group]
        try:
            toks = tok(texts, batch_size=BATCH_SIZE)
            tags = pos(toks, batch_size=BATCH_SIZE)
            deps = dep(toks, batch_size=BATCH_SIZE)
        except Exception as e:
            print(f'  [WARN] Batch failed at offset {start} ({e}); '
                  f'falling back to per-sentence for this group')
            toks, tags, deps = [], [], []
            for t in texts:
                try:
                    tk = tok(t)
                    toks.append(tk)
                    tags.append(pos(tk))
                    deps.append(dep(tk))
                except Exception:
                    toks.append(None)
                    tags.append(None)
                    deps.append(None)

        for g, tk, tg, dp in zip(group, toks, tags, deps):
            if tk is None or dp is None:
                n_failed += 1
                continue
            try:
                attrs = extract_from_dep(tk, tg, _parse_conll(dp), char_dict,
                                         g['sentence'], g['sentence_idx'], g['chapter'])
            except Exception as e:
                print(f"  [WARN] Skipping {g['chapter']}:{g['sentence_idx']}: {e}")
                n_failed += 1
                continue
            n_parsed += 1
            for canon, feats in attrs.items():
                corpus[canon]['active_verbs'].extend(feats['active_verbs'])

        print(f'  parsed {min(start + GROUP_SIZE, len(kept)):,}/{len(kept):,}', flush=True)

    stats = dict(n_total=n_total, n_matched=len(kept),
                 n_parsed=n_parsed, n_failed=n_failed,
                 n_names=len(all_names), leads=list(char_dict))
    return dict(corpus), stats


def main():
    """Extract the novels named on the command line."""
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning)

    if len(sys.argv) < 2:
        print('Usage: python extract_lead_attributes.py <text_name> [<text_name> ...]')
        sys.exit(1)

    texts = sys.argv[1:]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print('Loading HanLP models...', flush=True)
    t0 = time.time()
    tok = hanlp.load(hanlp.pretrained.tok.COARSE_ELECTRA_SMALL_ZH)
    dep = hanlp.load(hanlp.pretrained.dep.CTB9_UDC_ELECTRA_SMALL)
    pos = hanlp.load(hanlp.pretrained.pos.CTB9_POS_ELECTRA_SMALL)
    print(f'Models loaded in {time.time() - t0:.1f}s', flush=True)

    for n, text_name in enumerate(texts, 1):
        print(f'\n[{n}/{len(texts)}] {text_name}', flush=True)
        start = time.time()
        try:
            profile, stats = process_novel(text_name, tok, pos, dep)
        except FileNotFoundError as e:
            print(f'  [SKIP] {e}')
            continue

        with open(OUTPUT_DIR / f'{text_name}_attributes.json', 'w', encoding='utf-8') as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)

        elapsed = time.time() - start
        n_records = sum(len(feats['active_verbs']) for feats in profile.values())
        pct = stats['n_matched'] / stats['n_total'] * 100 if stats['n_total'] else 0
        print(f"  leads={stats['leads']} names={stats['n_names']}")
        print(f"  sentences: {stats['n_matched']:,}/{stats['n_total']:,} matched "
              f"({pct:.1f}%), {stats['n_failed']} failed")
        print(f'  {len(profile)} characters, {n_records:,} verbs, '
              f'{elapsed:.1f}s ({stats["n_matched"] / max(elapsed, 1e-9):.0f} sent/s)',
              flush=True)

    print('\n=== All novels complete ===')


if __name__ == '__main__':
    main()
