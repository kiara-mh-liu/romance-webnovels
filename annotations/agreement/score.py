#!/usr/bin/env python3
"""Inter-annotator agreement on verb interiority (paper Section 7.2).

Both coders labelled the 278 verbs interior, not_interior or unsure before
discussing their differences. Agreement is scored on the decision the
interiority_removal filter makes: interior and unsure verbs are excluded, the rest
are kept. Prints the confusion matrix, percent agreement and Cohen's kappa.

    python annotations/agreement/score.py
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def load_decisions(coder):
    """{verb: 'excluded' or 'kept'} for one coder."""
    labels = json.loads((HERE / f'{coder}_labels.json').read_text(encoding='utf-8'))
    return {w: 'kept' if label == 'not_interior' else 'excluded'
            for w, label in labels.items()}


def cohen_kappa(a, b):
    """Cohen's kappa of two aligned label lists."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[k] * count_b[k] for k in count_a) / n ** 2
    return (observed - expected) / (1 - expected)


def main():
    """Print the agreement statistics."""
    first, second = load_decisions('first_coder'), load_decisions('second_coder')
    words = list(first)
    a, b = [first[w] for w in words], [second[w] for w in words]
    agreement = sum(x == y for x, y in zip(a, b)) / len(words)
    print(f'Interiority coding, {len(words)} verbs')
    print(pd.crosstab(pd.Series(a, name='first coder'), pd.Series(b, name='second coder')))
    print(f"agreement {agreement:.1%}  Cohen's kappa {cohen_kappa(a, b):.3f}")


if __name__ == '__main__':
    main()
