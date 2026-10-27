#!/usr/bin/env python3
"""Show example sentences of one verb across the four lead roles.

A 2x2 grid (male lead and female lead above gong and shou) with three hand-selected
example sentences per role, their source novels and English translations, and the
verb's occurrence count for the role. The excerpts are in
config/verb_examples/diao.json, where [[...]] marks the translated verb phrase
set in bold.

Needs the Noto Serif CJK SC font (NotoSerifCJKsc-{Regular,Bold}.otf in
~/.fonts) for the Chinese text.

    python code/figures/plot_verb_examples.py

Writes output/figures/diao_examples.png
"""

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import BASE, ROLES, get_characters, load_metadata, pooled_verb_counts  # noqa: E402

EXAMPLES_FP = BASE / 'config' / 'verb_examples' / 'diao.json'
OUT_DIR = BASE / 'output' / 'figures'
FONT_DIR = Path.home() / '.fonts'

# Same palette as plot_lead_contrast_bars.py.
COOL, WARM = '#8e7cd8', '#efa05c'
INK, SECONDARY, MUTED = '#0b0b0b', '#52514e', '#898781'
PANEL_EDGE, BACKGROUND = '#dcdbd4', '#fcfcfb'

# Role key -> (panel label, accent colour, dashed accent line).
PANELS = {
    'bg_ml':   ('BG: Male Lead', COOL, False),
    'bg_fl':   ('BG: Female Lead', WARM, False),
    'bl_gong': ('BL: Gong', COOL, True),
    'bl_shou': ('BL: Shou', WARM, True),
}

# Layout, in points.
SCALE = 1.4
FIG_W = 1000
MARGIN, GAP, PAD = 12, 12, 12
COL_W = (FIG_W - 2 * MARGIN - GAP) / 2
TEXT_W = COL_W - 2 * PAD
ZH_LEAD, EN_LEAD, SRC_LEAD = 19.5 * SCALE, 16 * SCALE, 14 * SCALE
SRC_GAP, ZH_EN_GAP, EX_GAP = 15 * SCALE, 5 * SCALE, 11 * SCALE
HEAD_H, TITLE_H = 30 * SCALE, 48 * SCALE

LATIN = ['Liberation Serif', 'DejaVu Serif']
CJK = ['Noto Serif CJK SC']
F_TITLE = FontProperties(family=LATIN + CJK, size=17 * SCALE, weight='bold')
F_SUB = FontProperties(family=LATIN + CJK, size=12.5 * SCALE, style='italic')
F_HEAD = FontProperties(family=LATIN, size=14 * SCALE, weight='bold')
F_COUNT = FontProperties(family=LATIN, size=11.5 * SCALE)
F_SRC = FontProperties(family=LATIN + CJK, size=11 * SCALE)
F_ZH = FontProperties(family=CJK, size=11.5 * SCALE)
F_ZH_B = FontProperties(family=CJK, size=11.5 * SCALE, weight='bold')
F_EN = FontProperties(family=LATIN, size=12.5 * SCALE, style='italic')
F_EN_B = FontProperties(family=LATIN, size=12.5 * SCALE, style='italic', weight='bold')
BOLD = {id(F_ZH): F_ZH_B, id(F_EN): F_EN_B}

FULL_WIDTH = {',': '，', ':': '：', '?': '？', '!': '！', ';': '；'}
# Closing punctuation, kept off line starts.
NO_LINE_START = set('，。：；？！”’）……、')


class Measurer:
    """Cached text widths, in points."""

    def __init__(self, fig):
        """Use the figure's renderer and resolution."""
        self.renderer = fig.canvas.get_renderer()
        self.scale = 72 / fig.dpi
        self.cache = {}

    def width(self, s, fp):
        """Rendered width of a string in a font."""
        key = (s, id(fp))
        if key not in self.cache:
            extent = self.renderer.get_text_width_height_descent(s, fp, ismath=False)
            self.cache[key] = extent[0] * self.scale
        return self.cache[key]


def load_fonts():
    """Register the Chinese serif fonts with matplotlib."""
    for name in ('NotoSerifCJKsc-Regular.otf', 'NotoSerifCJKsc-Bold.otf'):
        fp = FONT_DIR / name
        if not fp.exists():
            sys.exit(f'Missing font {fp}')
        font_manager.fontManager.addfont(str(fp))


def zh_runs(s, word):
    """Split a Chinese sentence into (text, bold) runs, with the verb in bold."""
    s = ''.join(FULL_WIDTH.get(c, c) for c in s).replace('......', '……')
    s = re.sub(r'，\s+', '，', s)
    return [(p, p == word) for p in re.split(f'({re.escape(word)})', s) if p]


def en_runs(s):
    """Split a translation into (text, bold) runs at its [[...]] markers."""
    return [(p, i % 2 == 1) for i, p in enumerate(re.split(r'\[\[(.*?)\]\]', s)) if p]


def font(fp, bold):
    """The font, or its bold counterpart."""
    return BOLD[id(fp)] if bold else fp


def merge(line):
    """Join adjacent runs that share a bold flag."""
    out = []
    for text, bold in line:
        if out and out[-1][1] == bold:
            out[-1] = (out[-1][0] + text, bold)
        else:
            out.append((text, bold))
    return out


def wrap_zh(runs, m, width):
    """Greedy character-level wrapping."""
    lines, cur, cur_w = [], [], 0.0
    for c, bold in [(c, b) for text, b in runs for c in text]:
        w = m.width(c, font(F_ZH, bold))
        if cur and cur_w + w > width and c not in NO_LINE_START:
            lines.append(cur)
            cur, cur_w = [], 0.0
        cur.append((c, bold))
        cur_w += w
    if cur:
        lines.append(cur)
    return [merge(line) for line in lines]


def wrap_en(runs, m, width):
    """Greedy word-level wrapping that keeps each word's bold flag."""
    tokens = [(' ' if tok.isspace() else tok, b)
              for text, b in runs for tok in re.findall(r'\S+|\s+', text)]
    lines, cur, cur_w = [], [], 0.0
    for tok, bold in tokens:
        if tok == ' ' and not cur:
            continue
        w = m.width(tok, font(F_EN, bold))
        if tok != ' ' and cur and cur_w + w > width:
            while cur and cur[-1][0] == ' ':
                cur.pop()
            lines.append(cur)
            cur, cur_w = [], 0.0
        cur.append((tok, bold))
        cur_w += w
    if cur:
        lines.append(cur)
    return [merge(line) for line in lines]


def wrap_plain(text, m, fp, width):
    """Greedy word-level wrapping of unformatted text."""
    lines, cur = [], ''
    for tok in text.split(' '):
        candidate = f'{cur} {tok}' if cur else tok
        if cur and m.width(candidate, fp) > width:
            lines.append(cur)
            cur = tok
        else:
            cur = candidate
    return lines + [cur]


def layout_panel(examples, word, m):
    """Wrap a panel's examples. Returns (wrapped lines, panel height)."""
    wrapped, height = [], HEAD_H + 10
    for ex in examples:
        source = wrap_plain(f"Text name: {ex['title']} ({ex['title_en']})", m, F_SRC, TEXT_W)
        zh = wrap_zh(zh_runs(ex['zh'], word), m, TEXT_W)
        en = wrap_en(en_runs(ex['en']), m, TEXT_W)
        wrapped.append((source, zh, en))
        height += (SRC_GAP + (len(source) - 1) * SRC_LEAD + len(zh) * ZH_LEAD + ZH_EN_GAP
                   + len(en) * EN_LEAD + EX_GAP)
    return wrapped, height


def draw_line(ax, m, x, y, line, fp):
    """Draw one line of (text, bold) runs."""
    for text, bold in line:
        f = font(fp, bold)
        ax.text(x, y, text, fontproperties=f, color=INK, va='baseline', ha='left')
        x += m.width(text, f)


def draw_panel(ax, m, x, y, height, role, count, wrapped):
    """Draw one role's panel: header, occurrence count and examples."""
    label, color, dashed = PANELS[role]
    ax.add_patch(FancyBboxPatch((x, y), COL_W, height, boxstyle='round,pad=0,rounding_size=6',
                                facecolor='white', edgecolor=PANEL_EDGE, linewidth=1, zorder=0))
    ax.plot([x + 3, x + COL_W - 3], [y + 1.5, y + 1.5], color=color, linewidth=4,
            linestyle=(0, (3, 2)) if dashed else '-', solid_capstyle='butt', zorder=3)
    ax.text(x + PAD, y + 22 * SCALE, label, fontproperties=F_HEAD, color=INK, va='baseline')
    ax.text(x + COL_W - PAD, y + 22 * SCALE, f'{count:,} occurrences', fontproperties=F_COUNT,
            color=MUTED, va='baseline', ha='right')
    cy = y + HEAD_H + 8
    for source, zh, en in wrapped:
        cy += SRC_GAP
        for i, line in enumerate(source):
            cy += SRC_LEAD if i else 0
            ax.text(x + PAD, cy, line, fontproperties=F_SRC, color=SECONDARY, va='baseline')
        cy += 4 * SCALE
        for line in zh:
            cy += ZH_LEAD
            draw_line(ax, m, x + PAD, cy - 4 * SCALE, line, F_ZH)
        cy += ZH_EN_GAP
        for line in en:
            cy += EN_LEAD
            draw_line(ax, m, x + PAD, cy - 2 * SCALE, line, F_EN)
        cy += EX_GAP - 4 * SCALE


def main():
    """Lay out the four panels and save the figure."""
    load_fonts()
    spec = json.loads(EXAMPLES_FP.read_text(encoding='utf-8'))
    word = spec['word']
    meta = load_metadata()
    counts = {role: pooled_verb_counts(get_characters(meta, *ROLES[role]))[word]
              for role in PANELS}

    fig = plt.figure(dpi=200, facecolor=BACKGROUND)
    m = Measurer(fig)
    panels = {role: layout_panel(spec['examples'][role], word, m) for role in PANELS}
    heights = [h for _, h in panels.values()]
    row_h = [max(heights[:2]), max(heights[2:])]
    fig_h = TITLE_H + sum(row_h) + GAP + MARGIN

    fig.set_size_inches(FIG_W / 72, fig_h / 72)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(fig_h, 0)
    ax.axis('off')

    title = f"{spec['pinyin']} {word}"
    ax.text(MARGIN, 30 * SCALE, title, fontproperties=F_TITLE, color=INK, va='baseline')
    ax.text(MARGIN + m.width(title, F_TITLE) + 10, 30 * SCALE, f"“{spec['gloss']}”",
            fontproperties=F_SUB, color=SECONDARY, va='baseline')
    for i, (role, (wrapped, _)) in enumerate(panels.items()):
        row, col = divmod(i, 2)
        draw_panel(ax, m, MARGIN + col * (COL_W + GAP),
                   TITLE_H + (row_h[0] + GAP if row else 0), row_h[row],
                   role, counts[role], wrapped)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{spec['pinyin']}_examples.png"
    fig.savefig(out, dpi=200, facecolor=BACKGROUND)
    plt.close(fig)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
