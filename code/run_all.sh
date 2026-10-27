#!/usr/bin/env bash
# Reproduce the paper's tables and figures from the data shipped in this
# repository. Outputs go to output/.
set -euo pipefail
cd "$(dirname "$0")/.."

python code/figures/plot_metadata_overview.py                      # Tables 2 and 10, Figure 7

# Extraction evaluations and inter-annotator agreement
python evaluation/gemini_char_id/scoring.py                        # Section 6.1, Table 3
python evaluation/attribute_extraction/group_performance.py        # Section 6.2, Table 5
python annotations/agreement/score.py                              # Section 7.2

for v in all_verbs interiority_removal; do
    python code/bootstrap/prepare_counts.py --variant "$v"
    python code/bootstrap/run_bootstrap.py 1000 --variant "$v"
    python code/bootstrap/aggregate_leads.py --variant "$v"
    python code/analysis/fw_leads.py --variant "$v"                # word lists
done

python code/analysis/vocab_summary_table.py                        # Tables 6-8
python code/analysis/prior_sensitivity.py --variant all_verbs      # footnote 7
python code/analysis/fw_pov_matched.py --variant all_verbs         # Table 9
python code/analysis/sentences_per_character.py                    # Table 11

python code/figures/plot_lead_contrast_bars.py                     # Figure 3
python code/figures/plot_verb_agreement.py                         # Figure 4
python code/figures/plot_ml_neither_quadrant.py                    # Figure 5
python code/figures/ml_neither_usage.py                            # Section 7.3, Figure 5 usage counts
python annotations/theme_counts.py                                 # Section 7.3, theme counts
python code/figures/plot_verb_examples.py                          # Figure 8
