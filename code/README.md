# Code

Structure:

```
code/
  fw_core.py        shared utilities
  run_all.sh        run to reproduce
  preprocessing/    
  extraction/       
  bootstrap/        
  analysis/         
  figures/          produces figures
```

## `preprocessing/`

| Script | Does |
|---|---|
| `scrape_jjwxc_roles.py` | Finds each novel's JJWXC page and reads its character cards to assign male lead / female lead or 攻 / 受; used as reference only |
| `split_texts.py` | Splits each novel into chapters and sentences, and marks sentences that contain dialogue |
| `process_texts.py` | Sends 16 sampled chapters per novel to Gemini 2.5 Flash with the prompt in `prompts/` and saves the characters it finds |
| `build_charmaps.py` | Merges each novel's chapter outputs into one character map → `data/charmaps/` |

## `extraction/`

| Script | Does |
|---|---|
| `build_lead_names.py` | Turns each lead's character-map entry into the names used to find their sentences, applying three alias rules → `data/lead_names/` |
| `extract_attributes.py` | Extracts verb attributes on the HanLP dependency parse |
| `extract_lead_attributes.py` | Parses every sentence that mentions a lead and applies those rules |
| `export_lead_verbs.py` | Reduces the extracted verbs to per-lead counts without the sentences → `data/lead_verbs/` |

## `bootstrap/`

| Script | Does |
|---|---|
| `prepare_counts.py` | Builds a novel × verb count matrix for each lead role |
| `run_bootstrap.py` | Resamples the novels and computes contrasts each time |
| `aggregate_leads.py` | Summarizes each verb's z score across iterations: mean, 95% interval and robust flag |
| `generate_seeds.py` | Made `config/seeds.json`; not run in `run_all.sh` |

## `analysis/`

| Script | Does |
|---|---|
| `fw_leads.py` | The two main contrasts (male vs female lead, 攻 vs 受) on the full corpus, joined with the bootstrap → `bg_verbs.csv`, `bl_verbs.csv` |
| `prior_sensitivity.py` | Repeats the contrasts with other priors |
| `vocab_summary_table.py` | Vocabulary sizes, significant and robust counts, and overlaps between BL and BG roles, before and after interiority removal |
| `fw_pov_matched.py` | Robust-verb counts with POV held constant, BG and BL matched on books and tokens |
| `sentences_per_character.py` | Sentences with an extracted verb, per lead role |