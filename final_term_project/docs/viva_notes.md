# Viva Preparation Notes

Every member must understand the whole project. Read the report and run the notebook once; these are short answers to
likely questions, to be said in your own words.

## Problem and data

**What is the project about?** Phase I described differences between survey participants with a recorded positive and
negative dengue result. Phase II tests those differences and models the recorded result.

**What is the data?** 1,018 rows, 23 columns, public Mendeley survey (CC BY 4.0). 630 positive, 388 negative.
Self-reported, not laboratory-verified, not a random sample.

**What preparation did you do?** Phase I cleaning (district names), then 22 features. Temperature outside 99-107 °F and
text entries are missing (14 values). District becomes Dhaka / other. "Not sure" is its own category.

## Method choices

| Question | Short answer |
|---|---|
| Why Mann-Whitney U, not a t-test? | Scores are skewed, bounded and ordinal. It compares ranks and needs no normality. |
| What is rank-biserial r? | Chance a positive value is higher minus chance it is lower. -1 to 1; 0 means no difference. |
| Why Fisher's test sometimes? | Chi-square is unreliable when an expected cell count is below 5. |
| Why Holm correction? | 19 tests inflate false positives. Holm controls the family-wise error and is less strict than Bonferroni. |
| Why report effect sizes? | With about 1,000 rows, tiny differences can be "significant". |
| Why a majority baseline? | Predicting "positive" for everyone already gives 61.8% accuracy. |
| What is data leakage and how is it prevented? | Test information reaching training. Imputation, scaling and encoding are inside the pipeline, fitted on training rows only. |
| What is nested cross-validation? | The inner loop picks hyperparameters; the outer loop measures that whole procedure on rows the inner loop never saw. |
| Why stratify? | Keeps the 62/38 class balance in every split. |
| Why logistic regression when the forest scores higher? | The rule: keep it if within 0.01 AUC. The gap is 0.006 and it is interpretable. |
| What does C do? | Inverse penalty strength: larger C means less shrinkage. C = 10 was chosen. |
| Why ROC AUC? | Measures ranking quality at all thresholds. 0.5 is chance, 1 is perfect. |
| Recall and specificity? | Share of positives found (0.937) and share of negatives correctly cleared (0.987). |
| What is the Brier score? | Mean squared error of the predicted probabilities; lower is better. |
| What is permutation importance? | Drop in test AUC when one feature is shuffled. |
| Why no unsupervised learning? | The research questions are about the labelled result. |

## Results to remember

- 16 of 19 differences hold; rash, previous dengue and area type do not.
- Test: accuracy 0.956, AUC 0.985 (logistic regression); baseline accuracy 0.618.
- One group at a time (logistic CV AUC): exposure and background 0.583, fever 0.915, symptoms 0.945, pain and
  vomiting 0.966.
- Trained on Dhaka, tested elsewhere: AUC 0.973.

## The question you will most likely get

**"Your model is 95% accurate. Can it diagnose dengue?"** No. The answers are self-reported and may have been given
after participants knew their result; recruitment and test type are unknown; there is no external or
laboratory-confirmed validation. The score shows that the groups answered very differently in this survey, not that
symptoms can replace a test.

**Why are exposures significant but useless for prediction?** An 11-point difference between groups is real on average
but overlaps too much to classify an individual.

## Your own contribution

Phase II roles are not recorded in this repository. Agree them as a team, and be ready to explain what you did.
