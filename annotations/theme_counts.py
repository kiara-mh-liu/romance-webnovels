#!/usr/bin/env python3
"""Male-lead and gong verbs coded as intimacy/affection or smiling/laughing
(paper Section 7.3).

Counts the coded verbs whose primary category is the theme and that are
robust, or significant (z > 1.96) but not robust, for each role.

    python annotations/theme_counts.py --variant interiority_removal

Reads annotations.csv and the bootstrap results of the variant.
"""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from fw_core import CODES_FP, Z_THRESHOLD, load_verb_context  # noqa: E402

THEMES = ('intimacy-affection', 'smiling')
CONTRASTS = {'male lead': 'bg_ml_vs_fl', 'gong': 'bl_gong_vs_shou'}


def main():
    """Print the robust and significant-only verbs of each theme by role."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='interiority_removal')
    args = ap.parse_args()

    codes = pd.read_csv(CODES_FP)
    with contextlib.redirect_stdout(io.StringIO()):
        ctx = load_verb_context(args.variant)
    for theme in THEMES:
        verbs = set(codes.loc[codes.primary == theme, 'word'])
        for role, contrast in CONTRASTS.items():
            z = ctx.cross.set_index('word')[contrast]
            significant = {w for w in verbs if z.get(w, 0) > Z_THRESHOLD}
            robust = significant & ctx.robust[contrast]
            print(f'{theme}, {role}: {len(robust)} robust ({" ".join(sorted(robust))}), '
                  f'{len(significant - robust)} significant only '
                  f'({" ".join(sorted(significant - robust))})')


if __name__ == '__main__':
    main()
