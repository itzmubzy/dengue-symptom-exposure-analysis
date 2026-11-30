# Phase II Implementation Plan

> Execution: inline, task by task. No commits or pushes without the owner's approval.

**Goal:** Extend the Phase I dengue EDA with statistical testing, validated classification and robustness
checks, and package it to the Final-Term requirements (40 marks, report of at most 7 pages, due 20 December 2026).

**Architecture:** One Python module holds all logic, one executed notebook tells the story and writes every
table and figure to `outputs/`, and one script turns those outputs into the PDF report and README results.

**Tech stack:** pandas, numpy, SciPy, statsmodels, scikit-learn 1.9, matplotlib, seaborn, Jupyter, pypdf,
and Edge or Chrome (headless) for HTML-to-PDF.

## Constraints (from the requirements PDF)

- Build on Phase I; define an analytical/modelling objective tied to the research questions.
- Report: PDF, at most 7 pages excluding references, sections: Introduction; Dataset and Data Processing;
  Methodology; Results and Evaluation; Discussion; Conclusion and Limitations; References.
- Submit source code, report, raw and cleaned data, EDA outputs and visualisations.
- Cite all data, tools and resources. Do not fabricate or misrepresent results or contributions.

## Questions

| ID | Question | Method |
|---|---|---|
| RQ5 | Which Phase I differences hold after testing, and how large are they? | Mann-Whitney U, chi-square/Fisher, effect sizes, Holm; adjusted logistic model for exposures |
| RQ6 | How well can the recorded result be classified, against a majority baseline? | Dummy, logistic regression, decision tree, random forest; nested CV and a 20% holdout |
| RQ7 | Which feature groups and features carry the signal? | Ablation by Phase I RQ group, odds ratios, permutation importance |
| RQ8 | Are results stable under other preprocessing choices and another population? | Sensitivity runs, train Dhaka / test outside Dhaka, shuffled-label check |

## Decisions

- Raw data is copied unchanged (SHA-256 checked); Phase I cleaning is reproduced and its counts asserted.
- Model temperature: 99-107 °F valid, anything else missing, median-imputed inside the CV folds with an indicator.
  Inference keeps the Phase I 99-106 °F window.
- District is reduced to Dhaka / Other (most districts are tiny). "Not sure" stays its own category.
- Split: stratified 80/20, seed 42. Comparison: nested CV on the training part (outer 5-fold x 5 repeats,
  inner 5-fold grid search, ROC AUC).
- Final model rule: logistic regression if its CV AUC is within 0.01 of the best, because it is interpretable.
- Not done: unsupervised learning, boosting libraries, resampling, threshold tuning, slides.

## Tasks

- [x] 1. `tests/test_phase2.py` first, then data preparation in `src/phase2.py`; copy data. Check: tests pass.
- [x] 2. Statistics functions (tests first). Check: effect-size sign and Holm correction asserted.
- [x] 3. Modelling functions: pipeline, nested CV, holdout, bootstrap, ablation, sensitivity. Check: tests pass.
- [x] 4. Notebook `notebooks/Dengue_Phase_II_Modeling.ipynb`; execute with nbconvert. Check: no errors or warnings.
- [x] 5. `src/build_report.py` -> `report/Dengue_Final_Term_Report.pdf` and README results. Check: body <= 7 pages,
      pages inspected visually.
- [x] 6. `README.md` (project and root), `requirements.txt`, `docs/viva_notes.md`. Check: links resolve.
- [x] 7. Fresh end-to-end run from a clean copy, then review against the rubric.

## Review focus

1. Leakage: no label-derived column or full-data imputation reaches a model.
2. Reading a high AUC as diagnostic ability.
3. Numbers in the report drifting from the executed outputs.
4. Notebook failing when started from another folder.
5. Phase II contribution claims that the team has not confirmed.
