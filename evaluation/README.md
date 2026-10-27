# Evaluation

Structure:

```
evaluation/
  gemini_char_id/          Gemini character identification
  attribute_extraction/    HanLP verb attribution
```

## `gemini_char_id/`

| File | Does |
|---|---|
| `sample_chapters.py` | Draws 10 chapters (5 BG, 5 BL) that Gemini annotated → `sample.json` |
| `annotations.json` | Characters annotated by hand in each sampled chapter: name, aliases, gender |
| `gemini_output/` | Gemini's output for the sampled chapters |
| `scoring.py` | Matches annotated and Gemini characters on a shared name or alias, and prints character precision/recall/F1, canonical-name and gender accuracy, and alias precision/recall/F1 |

## `attribute_extraction/`

| File | Does |
|---|---|
| `sample_sentences.py` | Draws 100 sentences (50 BG, 50 BL) → `data/sample_verbs.json` |
| `sample_lead_sentences.py` | Draws 62 more sentences so that each lead role has 30 → `data/sample_verbs_leads.json` |
| `data/annotations.json` | (character, verb) pairs annotated by hand in each sampled sentence |
| `export_lead_records.py` | Looks up the (lead, verb) pairs the pipeline extracted from each sampled sentence → `data/lead_records.json` |
| `group_performance.py` | Scores those pairs against the annotations, overall and by genre and lead role, with bootstrap confidence intervals |
