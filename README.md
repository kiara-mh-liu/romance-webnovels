# He Smirked Smirkingly: Gender in Straight and "Boys' Love" Romance

This repo contains the code and data for *He Smirked Smirkingly: Gender in Straight and "Boys' Love" Romance
Webnovels*. The paper compares the verbs that distinguish the two leads of BL (danmei)
novels (攻 gong / 受 shou) with those that distinguish the male and female leads of BG
(straight romance) novels on JJWXC (晋江文学城), using Fightin' Words with a book-level
bootstrap.

The novel texts are under copyright and are not distributed. The repository ships the
verb counts the analysis runs on, so every reported result can be reproduced without
them, together with the code that produced that data from the texts.

## Reproducing the results

```bash
pip install -r requirements.txt
bash code/run_all.sh
```

This runs on the shipped data in `data/` and `config/` and writes everything to `output/`.
The bootstrap and the POV-matched analysis take about 10 minutes each on one CPU core.
The figures use the Liberation Serif and Noto Sans CJK SC fonts, and Figure 8 also needs
Noto Serif CJK SC in `~/.fonts`.

## Data

| Path | Contents |
|---|---|
| `data/bg_metadata.csv`, `data/bl_metadata.csv` | The 198-novel sample (99 BG, 99 BL): JJWXC novel ID, title, author, publication date, category, length, score, and the two lead names |
| `data/final_roles.csv` | Character role assigned to each lead |
| `data/charmaps/` | Per-novel character maps from Gemini: canonical names, aliases, gender |
| `data/lead_names/` | Names and aliases used to find each lead's sentences |
| `data/lead_verbs/` | Per-lead active-verb counts and number of contributing sentences |
| `data/chapter_sample_map.json` | Chapters sampled for character identification |
| `annotations/` | Manual coding of the distinctive verbs, which defines the `interiority_removal` filter |
| `config/seeds.json` | Bootstrap seeds |
| `config/label_positions/` | Label layouts of Figures 4 and 5 |
| `config/verb_examples/` | The excerpts and translations shown in Figure 8 |
| `prompts/0325_character_extraction.txt` | Character-identification prompt |

The metadata columns are documented in the header of each CSV.

## Full pipeline from the texts

Steps that read the novels expect them under `$WEBNOVELS_TEXT_DIR` (default
`text_data/`, ignored by git), with `full_texts/<title>.txt` as the starting point.
Intermediate files that contain text are written there as well.

1. `preprocessing/split_texts.py`: chapters and sentences, with quotation flags.
2. `preprocessing/process_texts.py`: Gemini 2.5 Flash character identification on 16
   sampled chapters per novel (needs `OPENAI_API_KEY` and `OPENAI_BASE_URL` for an
   OpenAI-compatible endpoint serving the model).
3. `preprocessing/build_charmaps.py`: per-novel character maps → `data/charmaps/`.
4. `preprocessing/scrape_jjwxc_roles.py`: lead roles scraped from JJWXC, for reference; the
   analysis uses `data/final_roles.csv`.
5. `extraction/build_lead_names.py`: lead names and aliases →
   `data/lead_names/`.
6. `extraction/extract_lead_attributes.py`: HanLP extraction over every chapter (rules in
   `extract_attributes.py`).
7. `extraction/export_lead_verbs.py`: verb counts → `data/lead_verbs/`.

## Citation

```bibtex
@inproceedings{liu2026smirked,
  title     = {He Smirked Smirkingly: Gender in Straight and ``Boys' Love'' Romance Webnovels},
  author    = {Liu, Kiara M. H. and Wilkens, Matthew},
  booktitle = {Anthology of Computers and the Humanities},
  volume    = {3},
  year      = {2026}
}
```

## License

Code is released under the MIT License (`LICENSE-CODE`).
