# Final-Term Project (Phase II): Dengue Statistical Testing and Classification

BDS3106 Programming for Data Science | Fall 2026-2027 | American International University-Bangladesh

**[Report (PDF)](report/Dengue_Final_Term_Report.pdf)** ·
**[Notebook with all outputs](notebooks/Dengue_Phase_II_Modeling.ipynb)** ·
**[Figures](outputs/figures/)** · **[Tables](outputs/tables/)** · **[Viva notes](docs/viva_notes.md)** ·
[Phase I (mid-term)](../README.md#phase-i-mid-term)

> **Not a diagnostic tool.** The data are self-reported and the test results are unverified. The high scores below
> describe this one survey and may reflect how it was collected.

## What was built

Phase I described how 1,018 survey participants with a positive and a negative recorded dengue result differ.
Phase II tests those differences and models the recorded result.

| ID | Question | Method |
|---|---|---|
| RQ5 | Which Phase I differences hold, and how large are they? | Mann-Whitney U, chi-square / Fisher, effect sizes, Holm, adjusted logistic model |
| RQ6 | How well can the recorded result be classified? | Baseline, logistic regression, decision tree, random forest; nested CV and 20% test set |
| RQ7 | Which information carries the signal? | Feature-group ablation, permutation importance, odds ratios |
| RQ8 | Are the results stable? | Sensitivity runs, Dhaka-to-other-districts test, shuffled-label check |

## Results

<!-- results:start -->
| Model | CV ROC AUC (mean ± SD) | Test accuracy | Test recall | Test specificity | Test ROC AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.500 ± 0.000 | 0.618 | 1.000 | 0.000 | 0.500 |
| **Logistic regression** (final) | 0.989 ± 0.008 | 0.956 | 0.937 | 0.987 | 0.985 |
| Decision tree | 0.970 ± 0.011 | 0.926 | 0.937 | 0.910 | 0.986 |
| Random forest | 0.995 ± 0.004 | 0.966 | 0.952 | 0.987 | 0.998 |

| Features available | CV ROC AUC (logistic regression) |
|---|---|
| Demographics + exposure (RQ4) | 0.583 |
| Fever (RQ1) | 0.915 |
| Early symptoms (RQ2) | 0.945 |
| Pain + vomiting (RQ3) | 0.966 |
| All features | 0.989 |

- **Statistics:** 16 of 19 Phase I differences hold after Holm correction (not: rash, previous dengue, area type (3 groups)).
- **Exposure:** adjusted odds ratio 1.73, 95% CI 1.26–2.38 for a household case and 1.69, 95% CI 1.20–2.39 for stagnant water, yet demographics plus exposure classify poorly (AUC 0.583).
- **Outside Dhaka:** trained on Dhaka only, logistic regression scores AUC 0.973 on the other districts.
<!-- results:end -->

![ROC AUC by feature group](outputs/figures/07_ablation.png)

![Effect sizes](outputs/figures/02_effect_sizes.png)

## How to run

Python 3.12 or newer. Run these from this folder (`final_term_project/`):

```bash
python -m pip install -r requirements.txt
python tests/test_phase2.py
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/Dengue_Phase_II_Modeling.ipynb
python src/build_report.py
```

1. The tests check data preparation, statistics and modelling rules.
2. The notebook (a few minutes) writes `data/processed/`, `outputs/figures/`, `outputs/tables/` and
   `outputs/results.json`. To read it interactively: `python -m jupyter notebook notebooks/`.
3. The report script writes the PDF, checks the 7-page limit and refreshes the results above. It needs Edge, Chrome or
   Chromium 131+; set `BROWSER_PATH` if it is not found.

The seed is 42. Other library versions may change the last digits. On Windows, a `KeyError` mentioning
`joblib_memmapping_folder` can appear after the notebook finishes; it is a temporary-folder clean-up message.

## Folder structure

```
final_term_project/
|-- README.md
|-- requirements.txt
|-- data/
|   |-- raw/Dengue_Raw_Research_Data_v1.csv     unchanged source file
|   `-- processed/                               dengue_clean.csv, dengue_model_ready.csv
|-- notebooks/Dengue_Phase_II_Modeling.ipynb     analysis with saved outputs
|-- src/
|   |-- phase2.py                                preparation, statistics, modelling
|   `-- build_report.py                          report and README results
|-- tests/test_phase2.py
|-- outputs/                                     figures/, tables/, results.json
|-- report/Dengue_Final_Term_Report.pdf
`-- docs/                                        plan.md, viva_notes.md
```

## Dataset and licence

Naim, M. N. I., & Hasan, A. (2026). *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from
Bangladesh* (Version 1). Mendeley Data. https://doi.org/10.17632/t2h5528tc4.1. Licence:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The processed files are derived from it: district names
standardised, derived columns added, and features encoded as listed in the report.

## Team

SAMIA AKTER (24-58809-2) · MD SALEH ABID (24-58816-2) · MD RYAN HAQUE JIM (24-58216-2) · K M MUBIN (24-57300-2)

AI assistance: Claude Code (Anthropic) was used to help write the code and draft the documents.
