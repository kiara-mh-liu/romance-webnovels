#!/usr/bin/env python3
"""Split each novel into chapters, and each chapter into sentences.

Chapters are cut at header lines matched by a generic regex (第X章, Chapter X,
☆、, numbered and 【】 headers), with per-novel patterns for three novels whose
headers follow no common format. Sentences come from HanLP's multilingual
sentence splitter (UD_CTB_EOS_MUL), re-merged so that a quotation split across
pieces stays in one sentence. Each sentence is flagged:

  has_quote     contains a “…” quotation
  has_nonquote  has at least 8 characters outside the first quotation

Chapters with 10 or fewer sentences get no sentence file, assumed to be a mistake.

Reads  $WEBNOVELS_TEXT_DIR/full_texts/<title>.txt
Writes $WEBNOVELS_TEXT_DIR/chapters/<title>_chapters/<i>.txt
       $WEBNOVELS_TEXT_DIR/sentences/<title>_sentences/<i>.csv

    python code/preprocessing/split_texts.py [--titles 难哄 天官赐福]
"""

import argparse
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import TEXT_DIR  # noqa: E402

FULL_TEXT_DIR = TEXT_DIR / 'full_texts'
CHAPTER_DIR = TEXT_DIR / 'chapters'
SENTENCE_DIR = TEXT_DIR / 'sentences'

GENERIC_HEADER = (
    r'^[ \t\u3000]*(?:正文\s*)?第\s*[一二三四五六七八九十百千万零\d]+\s*章[:：]?\s*[^\r\n]{0,20}\r?\n'  # 第X章
    r'|^[ \t\u3000]*[Cc]hapter\s*(?:\d+|[Oo]ne|[Tt]wo|[Tt]hree|[Ff]our|[Ff]ive|[Ss]ix|[Ss]even|[Ee]ight|[Nn]ine|[Tt]en)\s*[^\r\n]{0,20}\r?\n'  # Chapter X
    r'|^[ \t\u3000]*☆、[^\r\n]{0,20}\r?\n'  # ☆、标题
    r'|^[ \t\u3000]*\d+[.\uFF0E、]\s*[^\r\n]{0,6}(?<![。！!？…\.])\r?\n'  # 4. / 4、标题
    r'|^[ \t\u3000]*【(?:番外[^\r\n】]{0,10}|[0-9]{1,2})】\s*[^\r\n]{0,5}(?<![。！？…\.])\r?\n'  # 【番外】 / 【12】
)

_ARCS = ['天才演绎法', '窃国者诸侯', '全民进化史', '光明铸冕冠', '天下为棋局', '新时代地府',
         '众生为棋子', '永恒之序曲', '星空跃迁者', '时间旅行者', '妖魔万事屋', '传说之始',
         '不思议末日', '传说之终']

# Novels whose chapter headers need their own pattern (matched on the filename).
SPECIAL_HEADERS = {
    # Arc names, optionally followed by a number or a ［…］ suffix.
    '絕對主角［快穿］': rf'^(?:{"|".join(map(re.escape, _ARCS))})(?:\d+|［[^］]+］)?\n',
    # Bare title lines of 2-20 Han characters with an optional （…） suffix.
    '清冷大师姐总撩我': r'^(?![ \t　])[\u4e00-\u9fff]{2,20}(（[^）]{1,8}）)?\r?\n',
    # A space followed by a two-character title.
    '蝴蝶与鲸鱼': r'^[ ][\u4e00-\u9fff]{2}\n',
}


def read_text(fp):
    """Decode a novel file, trying RTF/HTML containers, BOMs, then UTF-8 and
    GB18030, with GBK (replacing errors) as the last resort."""
    data = Path(fp).read_bytes()
    head = data[:200]
    if head.startswith(b'{\\rtf'):
        return rtf_to_text(data)
    if head.lstrip().startswith(b'<!DOCTYPE') or head.lstrip().startswith(b'<html'):
        return re.sub(r'<[^>]+>', '', data.decode('utf-8', 'ignore'))
    if head.startswith(b'\xff\xfe') or head.startswith(b'\xfe\xff'):
        return data.decode('utf-16')
    if head.startswith(b'\xff\xfe\x00\x00') or head.startswith(b'\x00\x00\xfe\xff'):
        return data.decode('utf-32')
    for enc in ('utf-8', 'utf-8-sig', 'gb18030'):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    return data.decode('gbk', errors='replace')


def rtf_to_text(data: bytes) -> str:
    """Minimal RTF text extraction: \\uN and \\'xx escapes, control words dropped."""
    s = data.decode('latin-1', errors='ignore')
    s = re.sub(r'\\u(-?\d+)\??', lambda m: chr((int(m.group(1)) + (1 << 16)) % (1 << 16)), s)
    s = re.sub(r"\\'[0-9a-fA-F]{2}",
               lambda m: bytes.fromhex(m.group(0)[2:]).decode('latin-1', 'ignore'), s)
    s = re.sub(r'\\[a-zA-Z]+-?\d* ?', '', s)
    return s.replace('{', '').replace('}', '')


def split_chapters(fp):
    """Chapter strings, each starting at its header line."""
    pattern = next((p for key, p in SPECIAL_HEADERS.items() if key in str(fp)), GENERIC_HEADER)
    # Fold full-width digits, colons and spaces to half-width; unify newlines.
    text = unicodedata.normalize('NFKC', read_text(fp))
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    matches = list(re.finditer(pattern, text, flags=re.M))
    return [text[m.start():(matches[i + 1].start() if i + 1 < len(matches) else len(text))]
            for i, m in enumerate(matches)]


def merge_sentences(sentences):
    """Split HanLP's sentences on newlines, then merge any piece that opens a
    “ without closing it with the following pieces until the quote closes."""
    pieces = [p.strip() for s in sentences for p in s.splitlines() if p.strip()]
    merged, i = [], 0
    while i < len(pieces):
        current = pieces[i]
        if '“' in current and '”' not in current:
            left_final = [m.start() for m in re.finditer('“', pieces[i])][-1]
            right_final = -1
            i += 1
            while i < len(pieces) and right_final <= left_final:
                current += pieces[i]
                lefts = [m.start() for m in re.finditer('“', pieces[i])]
                rights = [m.start() for m in re.finditer('”', pieces[i])]
                left_final = lefts[-1] if lefts else -1
                right_final = rights[-1] if rights else -1
                i += 1
            merged.append(current)
        else:
            merged.append(current)
            i += 1
    return merged


def quote_flags(s):
    """(has_quote, has_nonquote) for one sentence."""
    if '“' in s and '”' in s:
        quote_len = s.index('”') - s.index('“') - 1
        return 1, int(len(s) - quote_len >= 8)
    return 0, int(len(s) >= 8)


def process_chapter(segment, text, save_path):
    """Split one chapter into flagged sentences and save them."""
    sentences = merge_sentences(segment(text))
    if len(sentences) <= 10:
        print(f'  {save_path.name}: {len(sentences)} sentences, not saved')
        return None
    flags = [quote_flags(s) for s in sentences]
    df = pd.DataFrame({'sentence': sentences,
                       'has_quote': [q for q, _ in flags],
                       'has_nonquote': [n for _, n in flags]})
    df.to_csv(save_path)
    return df


def process_novel(segment, fp):
    """Split one novel into chapter and sentence files."""
    title = fp.stem
    chapters = split_chapters(fp)
    chapters_dp = CHAPTER_DIR / f'{title}_chapters'
    sentences_dp = SENTENCE_DIR / f'{title}_sentences'
    print(f'{title}: {len(chapters)} chapters')

    # A novel is complete when its chapter directory holds one file per chapter;
    # otherwise both directories are rebuilt.
    if chapters_dp.is_dir():
        if sum(1 for e in chapters_dp.iterdir() if e.is_file()) == len(chapters):
            print('  already complete, skipping')
            return
        shutil.rmtree(chapters_dp)
        shutil.rmtree(sentences_dp, ignore_errors=True)
    chapters_dp.mkdir(parents=True)
    sentences_dp.mkdir(parents=True, exist_ok=True)

    for i, chapter in enumerate(chapters):
        (chapters_dp / f'{i}.txt').write_text(chapter)
        process_chapter(segment, chapter, sentences_dp / f'{i}.csv')


def main():
    """Split every novel, or those given with --titles."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--titles', nargs='*', help='novel titles to process (default: all)')
    args = ap.parse_args()

    import hanlp
    segment = hanlp.load(hanlp.pretrained.eos.UD_CTB_EOS_MUL)

    files = sorted(p for p in FULL_TEXT_DIR.glob('*.txt') if not p.name.startswith('.'))
    if args.titles:
        files = [p for p in files if p.stem in set(args.titles)]
    for fp in files:
        process_novel(segment, fp)


if __name__ == '__main__':
    main()
