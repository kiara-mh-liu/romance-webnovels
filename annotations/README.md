# Coding the distinctive verbs

Manual coding of the robust distinctive verbs (paper Sections 7.2 and 7.3): whether each
verb is observable from outside the character, plus thematic categories
(intimacy/affection, smiling/laughing, interiority, ...). The `interiority_removal` filter
variant removes the 79 verbs coded `observable_from_outside` = no or ambiguous
(`load_filters` in `code/fw_core.py`).

- `annotations.csv`: one row per coded verb, with its `primary` category, all
  applicable `tags`, `observable_from_outside` (yes / no / ambiguous) and notes. The codes
  are the ones agreed on after adjudication. The 278 verbs coded for the
  paper are those with at least 300 occurrences that are robust on the BG or BL axis; seven
  more are also included.
- `tags.csv`: the categories.
- `theme_counts.py`: the intimacy/affection and smiling/laughing counts in Section 7.3,
  from each verb's `primary` category.

## Inter-annotator agreement

`agreement/` holds both coders' labels for the 278 verbs before adjudication
(interior / not_interior / unsure, corresponding to `observable_from_outside` =
no / yes / ambiguous). The second coder saw each verb with its example sentences and none
of the first coder's labels or statistics.

```bash
python annotations/agreement/score.py
```

Agreement is scored on the exclude/keep decision (91.7%, κ = 0.801). `adjudication.csv`
lists the 33 verbs with different labels and the label agreed on in discussion.
