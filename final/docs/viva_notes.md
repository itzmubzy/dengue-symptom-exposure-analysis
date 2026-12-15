# Viva Preparation Notes

Every member must understand the whole project. Read the report, run the notebook once, and answer in your own words.

## Problem and data

**What is the project about?** Phase I described differences between survey participants with a recorded positive and
negative dengue result. Phase II tests those differences (RQ5) and models the recorded result with four classifiers.

**What is the data?** 1,018 rows (630 positive, 388 negative), public Mendeley survey. Self-reported, not
laboratory-verified, not a random sample.

**What preparation?** Phase I cleaning (district spellings, temperature kept to 99-106 °F), then 19 model features that
become 26 encoded columns. Numeric: median imputation and standardisation. Categorical: one-hot. Yes/no symptoms pass through.

## Method choices

| Question | Short answer |
|---|---|
| Why Mann-Whitney U, not a t-test? | Scores are skewed, bounded and ordinal. It compares ranks and needs no normality. |
| What is rank-biserial r? | Chance a positive value is higher minus chance it is lower; -1 to 1, 0 means no difference. |
| Why Fisher's test sometimes? | Chi-square is unreliable when an expected cell count is below 5. |
| Why Holm correction? | 19 tests inflate false positives; Holm controls the family-wise error and is less strict than Bonferroni. |
| Why only four models? | One per modelling idea: linear (logistic regression), kernel (SVM), single tree, ensemble (random forest), plus a majority-class baseline. |
| What are steps A to E? | A minimal preparation, B preprocessing, C PCA, D hyper-parameter tuning and ranking, E permutation importance and RQ blocks. |
| How was the best model picked? | Lowest mean rank over Accuracy, F1, AUC and RMSE in cross-validation on the training set only. |
| What is data leakage and how is it prevented? | Test information reaching training. Imputation, scaling and encoding sit inside the pipeline, fitted on training rows only. |
| Why stratify? | Keeps the 62/38 class balance in the 80/20 split and in every fold. |
| Why ROC AUC? | Measures ranking quality at every threshold; 0.5 is chance, 1 is perfect. |
| Why was PCA not kept? | 16 of 26 components are needed for 90% of the variance and the models were no better on components. |
| What is permutation importance? | Drop in test AUC when one feature is shuffled. |

## Results to remember

- RQ5: 16 of 19 differences hold after Holm correction; rash, previous dengue and area type do not.
- Selected model: SVM (RBF), C = 5, gamma = 0.05. Test (204 people): accuracy 0.980, F1 0.984, AUC 0.995.
- Others on the test set: logistic regression 0.951, decision tree 0.956, random forest 0.966 accuracy; majority baseline 0.618.
- One RQ block used alone (CV AUC): fever 0.922, early symptoms 0.949, pain and vomiting 0.983, exposure 0.535.
- Pain scores and vomiting carry the most signal; exposure factors add almost nothing to prediction.

## The question you will most likely get

**"Your model is 98% accurate. Can it diagnose dengue?"** No. The answers are self-reported and may have been given after
participants knew their result; recruitment and test type are unknown; there is no external or laboratory-confirmed
validation. The score shows the groups answered very differently in this survey, not that symptoms can replace a test.

**Why are exposures significant but useless for prediction?** The difference between groups is real on average but
overlaps too much to classify an individual.

## Your own contribution

Phase II roles are not recorded in this repository. Agree them as a team, and be ready to explain what you did.
