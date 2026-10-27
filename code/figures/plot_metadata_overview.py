#!/usr/bin/env python3
"""Produces tables for POV tags, length distribution, and
publication years.

    python code/figures/plot_metadata_overview.py

Writes output/metadata/{pov_tags,word_counts}.csv and
output/figures/publish_year.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import BASE, load_novels

FIGURES_DIR = BASE / 'output' / 'figures'
TABLES_DIR = BASE / 'output' / 'metadata'

GENRE_LABELS = {'bg': 'BG', 'bl': 'BL'}
MUTED = '#898781'
GRID = '#e1e0d9'
# Same warm/cool pair as plot_lead_contrast_bars.py.
LEAD_COLORS = {'bg': '#efa05c', 'bl': '#8e7cd8'}
SERIF_RC = {
    'font.family': ['Liberation Serif', 'DejaVu Serif', 'Noto Sans CJK SC'],
    'axes.unicode_minus': False,
    'font.size': 13, 'axes.titlesize': 15, 'axes.edgecolor': '#c3c2b7',
}

POV_LABELS = {
    '女主': 'Female Lead',
    '男主': 'Male Lead',
    '主受': 'Shou POV',
    '主攻': 'Gong POV',
    '互攻': 'Switch',
    '双视角': 'Dual POV',
    '不明': 'Unclear',
}


def load_data():
    """The 198-novel sample, with publication year and POV tag columns."""
    df = load_novels()
    print(f"Corpus: {len(df)} works ({(df['romance_genre'] == 'bg').sum()} BG / "
          f"{(df['romance_genre'] == 'bl').sum()} BL)")
    df['year'] = pd.to_datetime(df['publish_date'], format='%Y-%m-%d %H:%M:%S').dt.year
    df['pov'] = df['category'].str.split('-', expand=True)[4]
    return df


def print_authors(df):
    """Print the number of unique authors per genre."""
    n_works = df.groupby('romance_genre').size()
    n_authors = df.groupby('romance_genre')['author'].nunique()
    for g in ('bg', 'bl'):
        print(f'Unique authors {GENRE_LABELS[g]}: {n_authors[g]} ({n_works[g]} works)')


def style_axes(ax):
    """Apply the shared axis style."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(MUTED)
    ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def plot_publish_year(df):
    """Draw and save the publication-year bar chart."""
    year_counts = df.groupby(['year', 'romance_genre']).size().unstack(fill_value=0)
    year_counts = year_counts.reindex(columns=['bg', 'bl'], fill_value=0)
    years = year_counts.index
    n_bg, n_bl = int(year_counts['bg'].sum()), int(year_counts['bl'].sum())

    with plt.rc_context(SERIF_RC):
        fig, ax = plt.subplots(figsize=(10, 5))
        width = 0.4
        x = range(len(years))
        ax.bar([i - width / 2 for i in x], year_counts['bg'], width=width,
               color=LEAD_COLORS['bg'], label=f'BG (n={n_bg})', zorder=3)
        ax.bar([i + width / 2 for i in x], year_counts['bl'], width=width,
               color=LEAD_COLORS['bl'], label=f'BL (n={n_bl})', zorder=3)
        ax.set_xticks(list(x))
        ax.set_xticklabels(years, rotation=45)
        ax.set_xlabel('Publication year')
        ax.set_ylabel('Number of works')
        ax.set_title(f'Publication year by genre ({n_bg + n_bl} works)')
        style_axes(ax)
        ax.legend(frameon=False)
        plt.tight_layout()
        out = FIGURES_DIR / 'publish_year.png'
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.close()
    print(f'Wrote {out}')


def write_pov_table(df):
    """Number of works per POV tag, by genre."""
    counts = (df.groupby(['romance_genre', 'pov']).size().rename('n').reset_index()
              .sort_values(['romance_genre', 'n'], ascending=[True, False]))
    counts.insert(2, 'point_of_view', counts['pov'].map(POV_LABELS))
    out = TABLES_DIR / 'pov_tags.csv'
    counts.rename(columns={'romance_genre': 'genre', 'pov': 'tag'}).to_csv(out, index=False)
    print(f'Wrote {out}')


def write_word_count_table(df):
    """Length distribution by genre and combined, from JJWXC's word-count field
    (Chinese characters, including punctuation)."""
    groups = [(GENRE_LABELS[g], df.loc[df['romance_genre'] == g, 'word_count'])
              for g in ('bg', 'bl')] + [('Combined', df['word_count'])]
    table = pd.DataFrame([{'genre': label, 'works': len(wc), 'min': wc.min(),
                           'q1': wc.quantile(0.25), 'median': wc.median(),
                           'q3': wc.quantile(0.75), 'max': wc.max(), 'total': wc.sum()}
                          for label, wc in groups])
    out = TABLES_DIR / 'word_counts.csv'
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f'Wrote {out}')


def main():
    """Write the corpus tables and figure."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    print_authors(df)
    plot_publish_year(df)
    write_pov_table(df)
    write_word_count_table(df)


if __name__ == '__main__':
    main()
