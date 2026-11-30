"""Build the PDF report and the README results block from the notebook outputs.

Run after the notebook:  python src/build_report.py
Needs Microsoft Edge, Google Chrome or Chromium (version 131 or newer, for page numbers).
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
TABLES, FIGURES, REPORT = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures", ROOT / "report"
PDF = REPORT / "Dengue_Final_Term_Report.pdf"
MAX_PAGES = 7
MODELS = ["Majority baseline", "Logistic regression", "Decision tree", "Random forest"]

R = json.loads((ROOT / "outputs" / "results.json").read_text(encoding="utf-8"))
read = lambda name, **kw: pd.read_csv(TABLES / f"{name}.csv", **kw)
tests = read("group_tests").set_index("variable")
adjusted = read("adjusted_exposure_odds").set_index("term")
ablation = read("ablation")
sensitivity = read("sensitivity")
holdout = read("dhaka_holdout").set_index("model")
errors = read("error_analysis").set_index("group")
importance = read("permutation_importance")

final = R["final_model"]
cv, test, ci = R["cv"], R["test"], R["final_ci"]
fm = test[final]


def table(header, rows, caption, widths=None):
    cols = "".join(f'<col style="width:{w}%">' for w in widths) if widths else ""
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    head = "".join(f"<th>{h}</th>" for h in header)
    return (f'<div class="block"><p class="caption">{caption}</p><table><colgroup>{cols}</colgroup>'
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def figure(name, caption, width=100):
    return (f'<figure><img src="{(FIGURES / (name + ".png")).as_uri()}" style="width:{width}%">'
            f'<figcaption>{caption}</figcaption></figure>')


def p_text(p):
    return "&lt;0.001" if p < 0.001 else f"{p:.3f}"


def ablation_value(group, model, column="cv_auc"):
    return ablation[(ablation["group"] == group) & (ablation["model"] == model)][column].iloc[0]


def odds(term):
    row = adjusted.loc[term]
    return f"{row['odds_ratio']:.2f}, 95% CI {row['ci_low']:.2f}–{row['ci_high']:.2f}"


def pipeline_figure():
    steps = [("Phase I", "Raw CSV, audit, cleaning"), ("Features", "22 inputs, in-fold preprocessing"),
             ("RQ5", "Tests and effect sizes"), ("RQ6", "Nested CV, holdout"),
             ("RQ7", "Ablation, importance"), ("RQ8", "Sensitivity checks")]
    cells = '<span class="arrow">→</span>'.join(f"<div><b>{a}</b><br>{b}</div>" for a, b in steps)
    return f'<figure><div class="flow">{cells}</div><figcaption><b>Figure 1.</b> Phase II workflow.</figcaption></figure>'


def build_html():
    d = R["data"]
    stats_rows = []
    for name, r in tests.iterrows():
        if name == "Area type (3 groups)":
            stats_rows.append([r["rq"], name, "–", "–", f"V = {r['effect']:.3f}", p_text(r["p_holm"])])
        elif r["effect_name"] == "rank-biserial r":
            stats_rows.append([r["rq"], name, f"{r['positive']:g}", f"{r['negative']:g}",
                               f"r = {r['effect']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]", p_text(r["p_holm"])])
        else:
            stats_rows.append([r["rq"], name, f"{r['positive']:.1f}%", f"{r['negative']:.1f}%",
                               f"{r['effect']:+.1f} pp [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]", p_text(r["p_holm"])])
    stats_rows.sort(key=lambda row: row[0])

    model_rows = [[m, f"{cv[m]['roc_auc_mean']:.3f} ± {cv[m]['roc_auc_std']:.3f}",
                   f"{cv[m]['balanced_accuracy_mean']:.3f}", f"{test[m]['accuracy']:.3f}", f"{test[m]['recall']:.3f}",
                   f"{test[m]['specificity']:.3f}", f"{test[m]['f1']:.3f}", f"{test[m]['roc_auc']:.3f}",
                   f"{test[m]['brier']:.3f}"] for m in MODELS]
    robust_rows = [[r["variant"], int(r["features"]), f"{r['cv_auc']:.3f} ± {r['cv_auc_sd']:.3f}",
                    f"{r['cv_balanced_accuracy']:.3f}"] for _, r in sensitivity.iterrows()]
    holdout_rows = [[m, f"{r['roc_auc']:.3f}", f"{r['balanced_accuracy']:.3f}", f"{r['recall']:.3f}",
                     f"{r['specificity']:.3f}"] for m, r in holdout.iterrows()]
    best = R["best_params"]
    base = test["Majority baseline"]["accuracy"]
    context = "Demographics + exposure (RQ4)"
    singles = ["Fever (RQ1)", "Early symptoms (RQ2)", "Pain + vomiting (RQ3)"]
    top3 = importance.head(3)
    fn = errors.loc["False negative"]
    tp = errors.loc["Correct positive"]
    water, house = tests.loc["Stagnant water nearby"], tests.loc["Household case (14 days)"]

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Dengue Final-Term Project Report (Phase II)</title><style>
@page {{ size: A4; margin: 15mm 15mm 17mm;
  @bottom-left {{ content: "BDS3106 Programming for Data Science | Final-Term Project, Phase II | Fall 2026–2027";
                  font: 7.5pt 'Times New Roman', serif; color: #555; }}
  @bottom-right {{ content: "Page " counter(page); font: 7.5pt 'Times New Roman', serif; color: #555; }} }}
body {{ font: 10pt/1.32 'Times New Roman', serif; color: #111; margin: 0; }}
h1 {{ font-size: 16pt; text-align: center; margin: 0 0 4px; }}
.authors {{ text-align: center; font-size: 9pt; margin: 0 0 8px; }}
.abstract {{ border: 1.2px solid #14305c; background: #f2f5fa; padding: 6px 9px; font-size: 9.3pt; }}
h2 {{ font-size: 12pt; color: #14305c; margin: 10px 0 4px; break-after: avoid; }}
h3 {{ font-size: 10.3pt; margin: 7px 0 3px; break-after: avoid; }}
p {{ margin: 0 0 5px; text-align: justify; }}
ul {{ margin: 2px 0 6px; padding-left: 17px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8.3pt; }}
th {{ background: #14305c; color: white; text-align: left; padding: 2px 4px; }}
td {{ border: 0.6px solid #aab; padding: 1.5px 4px; vertical-align: top; }}
tbody tr:nth-child(even) {{ background: #f2f5fa; }}
.block, figure {{ break-inside: avoid; margin: 5px 0 7px; }}
.caption, figcaption {{ font-size: 8.5pt; margin: 0 0 3px; }}
figure {{ text-align: center; }} figcaption {{ margin-top: 2px; text-align: left; }}
.flow {{ display: flex; align-items: stretch; font-size: 8pt; }}
.flow div {{ flex: 1; border: 1.2px solid #1f5fa8; background: #dcebfa; border-radius: 4px; padding: 3px; }}
.arrow {{ align-self: center; padding: 0 3px; }}
.references {{ break-before: page; }} .references li {{ margin-bottom: 3px; overflow-wrap: anywhere; }}
</style></head><body>

<h1>Dengue Symptoms, Fever and Exposure Factors in a Bangladeshi Survey: Statistical Testing and Classification</h1>
<p class="authors">SAMIA AKTER (24-58809-2) · MD SALEH ABID (24-58816-2) · MD RYAN HAQUE JIM (24-58216-2) ·
K M MUBIN (24-57300-2)<br>Department of Data Science, American International University-Bangladesh (AIUB)</p>
<div class="abstract"><b>Abstract.</b> Phase II extends a descriptive study of {d['rows']:,} survey participants
({d['positive']} recorded dengue-positive, {d['negative']} negative). {R['tests']['significant']} of
{R['tests']['total']} group differences remained after Holm correction. A {final.lower()} model reached a test ROC AUC
of {fm['roc_auc']:.3f} (95% CI {ci['roc_auc']['ci_low']:.3f}–{ci['roc_auc']['ci_high']:.3f}) and an accuracy of
{fm['accuracy']:.1%} against a majority baseline of {base:.1%}. Fever, symptom and pain features each separated the
groups well; demographics and exposure did not. The unusually strong separation in self-reported, unverified data may
reflect how the data were collected, so it must not be read as diagnostic performance.</div>

<h2>1. Introduction</h2>
<p><b>Problem and motivation.</b> Bangladesh recorded 321,179 dengue cases and 1,705 deaths in the 2023 outbreak
[2]. Common dengue symptoms are shared with other illnesses and many infections are mild or silent [1]. Phase I
[15] described how survey answers differ between participants with a positive and a negative recorded test result. It did
not say whether those differences are statistically reliable or how well the answers, taken together, separate the two
groups.</p>
<p><b>Objective.</b> To quantify the Phase I differences with uncertainty, then model the <i>recorded</i> result from
the survey answers, identify which information carries the signal and test how stable the findings are.</p>
<p><b>Research questions.</b> Phase I: RQ1 fever duration and temperature; RQ2 early symptoms; RQ3 pain scores and
vomiting; RQ4 exposure and area. Phase II adds:</p>
<ul><li><b>RQ5:</b> Which Phase I differences hold after statistical testing, and how large are they?</li>
<li><b>RQ6:</b> How well can the recorded result be classified compared with a majority baseline?</li>
<li><b>RQ7:</b> Which feature groups and individual features carry the signal?</li>
<li><b>RQ8:</b> Are the results stable under other preprocessing choices and for participants outside Dhaka?</li></ul>

<h2>2. Dataset and Data Processing</h2>
<p><b>Source.</b> <i>Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh</i>
(Mendeley Data, Version 1, CC BY 4.0) [3]: {d['rows']:,} rows and {d['columns']} columns from a bilingual
English–Bengali questionnaire covering demographics, exposure, fever, four 0–10 pain scores, vomiting, eight early
symptoms and the recorded result. Answers are self-reported; test type, timing and laboratory verification are not
given. The sample is not random (about 71% Dhaka district, 75% male, 82% urban; 23 participants under 18). The file has
no names or contact details.</p>
<p><b>Phase I preparation (reproduced and asserted).</b> 296 district values had trailing spaces and 4 were spelling
variants; correcting them reduced 28 labels to 18. Temperature was stored as text, with 12 blanks, one district name
and one value of 8 °F. No rows were deleted and the raw file is unchanged.</p>
<p><b>Relevant Phase I findings.</b> Positive participants had higher median temperature (104 vs 102 °F), pain scores
and vomiting; appetite loss, fatigue and nausea were far more frequent among them, abdominal pain and diarrhea less
frequent; household cases and stagnant water went with a higher positive share.</p>
{table(["Step", "Phase II rule", "Reason"], [
    ["Target", "1 = recorded positive, 0 = negative", "Binary classification"],
    ["Temperature", "Valid from 99 to 107 °F, otherwise missing", f"{d['temp_missing_model']} values missing; 107 °F is high but possible"],
    ["Imputation", "Median plus missing indicator, fitted in each training fold", "Missingness differed by group in Phase I; no test leakage"],
    ["District", "Dhaka / other", "11 of 18 districts have fewer than 10 records"],
    ["Categories", 'One-hot encoded; "Not sure" kept as its own level', 'It differed from "No" in Phase I'],
    ["Scaling", "Numeric features standardised in each training fold", "Needed for penalised logistic regression"],
    ["Excluded", "Result text, derived label, original district and temperature text", "Leakage or duplication"],
], "<b>Table 1.</b> Data and feature preparation.", [14, 45, 41])}
<p>The {d['features']} features form four groups that follow the Phase I questions: demographics and exposure (7), fever
(2), early symptoms (8), and pain with vomiting (5). The largest absolute Spearman correlation between numeric features
is {R['max_abs_spearman']:.2f}, so none was removed for redundancy. No two participants share identical feature values.</p>

<h2>3. Methodology</h2>
{pipeline_figure()}
<h3>3.1 Group comparisons (RQ5)</h3>
<p>Skewed, bounded measures were compared with the Mann-Whitney U test [4] and summarised by the rank-biserial
correlation r (share of positive–negative pairs where the positive value is higher minus the share where it is lower),
with percentile bootstrap intervals. Temperature kept the Phase I 99–106 °F window. Symptoms were compared as
percentages answering "Yes"; exposures as the positive share of "Yes" versus "No". These used chi-square, or Fisher's
exact test for expected counts below 5, with Newcombe intervals [5]. All {R['tests']['total']} p-values were adjusted
together by the Holm method [6]. An unpenalised logistic regression adjusted the three exposures for each other, age,
gender, district group and area type.</p>
<h3>3.2 Classification (RQ6)</h3>
<p>Four models of increasing flexibility were chosen: a majority-class baseline; L2-penalised logistic regression
(interpretable, additive); a decision tree (readable rules, interactions); and a random forest of 300 trees [7]
(flexible reference). A stratified 20% test set ({R['split']['test']} rows) was held out, seed 42. On the remaining
{R['split']['train']} rows, nested cross-validation compared the models: 5 outer folds repeated 5 times, with an inner
5-fold grid search on ROC AUC. Grids: C ∈ {{0.01, 0.1, 1, 10}}; tree depth 2–5 and minimum leaf 5 or 20; forest depth
4, 8 or unlimited and minimum leaf 1 or 5. The final model was fixed from cross-validation only: logistic regression
if within 0.01 AUC of the best. Test metrics are accuracy, balanced accuracy, precision, recall, specificity, F1, ROC
AUC, average precision and Brier score at a 0.5 threshold, with 2,000-resample bootstrap intervals.</p>
<h3>3.3 Interpretation and robustness (RQ7, RQ8)</h3>
<p>Models were refitted on one feature group at a time (ablation). Permutation importance measured the drop in test AUC
over 30 shuffles of each feature. Odds ratios came from the logistic model with 500 bootstrap refits. Sensitivity runs
changed one preparation choice at a time (training rows only). A second check trained on Dhaka participants and tested
on all others. Fifty label-shuffled runs checked the pipeline for leakage. Implementation: Python with pandas [11], NumPy [12],
SciPy [8], statsmodels [9], scikit-learn [10], Matplotlib [13] and seaborn [14]; all preprocessing sits inside a scikit-learn
pipeline and the functions are covered by assertion tests.</p>

<h2>4. Results and Evaluation</h2>
<h3>4.1 RQ5: Statistical comparison</h3>
{table(["RQ", "Measure", "Positive", "Negative", "Effect [95% CI]", "Holm p"], stats_rows,
       "<b>Table 2.</b> Group comparisons. Numeric rows show medians and rank-biserial r; symptom rows show % answering "
       "Yes in each result group; exposure rows (RQ4) show the positive share among Yes (Positive column) and No "
       "(Negative column) answers.", [6, 27, 11, 11, 33, 12])}
<p>The differences that remain vary widely in size. Temperature (r = {tests.loc['Maximum temperature (°F)', 'effect']:.2f}),
headache (r = {tests.loc['Headache score', 'effect']:.2f}) and appetite loss
({tests.loc['Appetite loss', 'effect']:+.1f} pp) are large, whereas fever duration is reliable but small
(r = {tests.loc['Fever duration (days)', 'effect']:.2f}). Rash, previous dengue and area type did not pass the
correction. Unadjusted, the positive share was higher by {house['effect']:.1f} pp with a household case and by
{water['effect']:.1f} pp with stagnant water.</p>
{figure("02_effect_sizes", "<b>Figure 2.</b> Effect sizes with 95% intervals.", 96)}
{figure("03_adjusted_odds", "<b>Figure 3.</b> Adjusted odds ratios from the exposure model.", 70)}
<p>After adjustment, a household case (odds ratio {odds('Household case (14 days): Yes (vs No)')}) and stagnant water
({odds('Stagnant water nearby: Yes (vs No)')}) remained associated with a positive result. The stagnant-water "Not sure"
group had the highest ratio ({adjusted.loc['Stagnant water nearby: Not sure (vs No)', 'odds_ratio']:.2f}). Previous
dengue had {odds('Previous dengue: Yes (vs No)')}: an interval barely above 1, not corrected for multiple testing and
not matched by the unadjusted test, so the evidence is weak.</p>

<h3>4.2 RQ6: Classification performance</h3>
{table(["Model", "CV ROC AUC", "CV bal. acc.", "Test acc.", "Recall", "Specif.", "F1", "Test AUC", "Brier"],
       model_rows, f"<b>Table 3.</b> Nested cross-validation ({R['split']['train']} rows, mean ± SD) and test results "
       f"({R['split']['test']} rows).", [21, 15, 10, 10, 9, 9, 8, 10, 8])}
<p>All three learned models are far above the baseline. The random forest had the highest cross-validated AUC, only
{cv['Random forest']['roc_auc_mean'] - cv['Logistic regression']['roc_auc_mean']:.3f} above logistic regression, so the
pre-set rule selected <b>{final.lower()}</b> (C = {best[final]['model__C']}). Its test accuracy was {fm['accuracy']:.3f}
(95% CI {ci['accuracy']['ci_low']:.3f}–{ci['accuracy']['ci_high']:.3f}), recall {fm['recall']:.3f}
({ci['recall']['ci_low']:.3f}–{ci['recall']['ci_high']:.3f}) and specificity {fm['specificity']:.3f}
({ci['specificity']['ci_low']:.3f}–{ci['specificity']['ci_high']:.3f}). The forest was also slightly ahead on the test
set. Grid search chose tree depth {best['Decision tree']['model__max_depth']} and forest depth
{best['Random forest']['model__max_depth']}. Logistic regression chose the weakest penalty in the grid.</p>
{figure("04_roc_pr_calibration", "<b>Figure 4.</b> Test-set ROC, precision-recall and calibration curves.")}
{figure("05_confusion_matrices", "<b>Figure 5.</b> Test-set confusion matrices at a 0.5 threshold.")}
<p><b>Error analysis.</b> The final model missed {fm['fn']:.0f} of {fm['fn'] + fm['tp']:.0f} positives and raised {fm['fp']:.0f} false
alarm among {fm['fp'] + fm['tn']:.0f} negatives. Missed positives were atypical: median muscle-pain score
{fn['Muscle pain score']:g} against {tp['Muscle pain score']:g} for detected positives, and headache
{fn['Headache score']:g} against {tp['Headache score']:g}. With shuffled labels the mean AUC over
{R['shuffled_auc']['runs']} runs was {R['shuffled_auc']['mean']:.3f} (maximum {R['shuffled_auc']['max']:.3f}).</p>

<h3>4.3 RQ7: Where the signal comes from</h3>
{figure("07_ablation", "<b>Figure 6.</b> ROC AUC when only one feature group is available.", 78)}
<p>Demographics and exposure alone were close to chance (logistic regression CV AUC
{ablation_value(context, 'Logistic regression'):.3f}, balanced accuracy
{ablation_value(context, 'Logistic regression', 'cv_balanced_accuracy'):.3f}). Each of the other groups reached a CV AUC
of at least {ablation[ablation['group'].isin(singles)]['cv_auc'].min():.3f} on its own. Permutation importance ranked
{", ".join(f"{r['feature']} ({r['mean']:.3f})" for _, r in top3.iterrows())} highest. The drops are small
because correlated features substitute for one another.</p>
{figure("08_permutation_importance", "<b>Figure 7.</b> Permutation importance of the final model on the test set.", 66)}
<p>The logistic odds ratios agreed in direction with Phase I for appetite loss, fatigue, nausea, temperature and chills.
Several bootstrap intervals span an order of magnitude or more, a sign of near-separation, so their sizes are not
interpreted (full table in the outputs). Joint pain reverses: it is higher in positive participants on its own, but
its odds ratio is below 1 (interval includes 1) once correlated features are in the model.</p>

<h3>4.4 RQ8: Robustness</h3>
{table(["Preparation variant (logistic regression)", "Features", "CV ROC AUC", "CV bal. acc."], robust_rows,
       "<b>Table 4.</b> Sensitivity analyses on the training rows.", [52, 12, 20, 16])}
{table(["Model", "ROC AUC", "Balanced acc.", "Recall", "Specificity"], holdout_rows,
       f"<b>Table 5.</b> Trained on Dhaka (n = {int(holdout['train_n'].iloc[0])}), tested on other districts "
       f"(n = {int(holdout['test_n'].iloc[0])}). District and area type are excluded.", [32, 17, 19, 16, 16])}
<p>No preparation choice changed the AUC materially. Removing every early symptom still left a high score, because
temperature, pain and vomiting carry overlapping information. Scores for participants outside Dhaka were slightly
lower than in cross-validation but still high.</p>

<h2>5. Discussion</h2>
<p><b>Answers to the questions.</b> (RQ5) Most Phase I differences are reliable, with large effects for temperature,
headache, muscle pain, appetite loss and fatigue. (RQ6) The recorded result can be classified far better than the
baseline, and a simple additive model performs almost as well as a random forest. (RQ7) The signal lies in what
participants reported about their illness, not in who they are or their exposure. (RQ8) The pattern survives the
preprocessing changes tried and appears in participants outside Dhaka.</p>
<p><b>Association is not prediction.</b> Household cases and stagnant water are statistically associated with a positive
result, yet exposure and background features classify almost no better than chance. A difference of about 11 pp between
groups says little about any one person.</p>
<p><b>Why the high scores need caution.</b> Separation this strong is unexpected for symptoms shared by many febrile
illnesses: nearly every positive participant reported appetite loss
({tests.loc['Appetite loss', 'positive']:.1f}%) and fatigue ({tests.loc['Fatigue / weakness', 'positive']:.1f}%).
Possible explanations that this file cannot rule out are that participants knew their result when answering, that
negatives were recruited from a different kind of population, or that answers were collected differently for the two
groups. Neither cross-validation, the test set nor the Dhaka check can detect such bias, because all of them reuse the
same collection process.</p>
<p><b>Implications.</b> The results justify a prospective study, not a screening tool. Its answers should be recorded
before the test result is known, with laboratory-confirmed outcomes.</p>

<h2>6. Conclusion and Limitations</h2>
<p>Phase II confirmed most Phase I differences, measured their size and showed that survey answers separate the recorded
results strongly (test ROC AUC {fm['roc_auc']:.3f} for the interpretable final model), driven by fever, symptoms and
pain. This describes one dataset and is not evidence of diagnostic accuracy.</p>
<p><b>Limitations.</b> (i) Self-reported, retrospective answers and unverified test results of unknown type and timing.
(ii) A non-random sample concentrated in Dhaka, mostly male and urban. (iii) No external or later-period validation.
(iv) A {R['split']['test']}-row test set from a single split; early exploratory model runs used all rows while the
study was being planned, so the test set was not completely unseen by the analysts. (v) Unstable odds ratios; correlated features share
importance. (vi) The 0.5 threshold was not tuned for any use. (vii) Sensitivity comparisons are descriptive. (viii)
Consent for 23 minors cannot be verified from the public file.</p>
<p><b>Future work.</b> External validation on independently collected laboratory-confirmed data; clarification of the
survey protocol with the dataset authors; calibration and threshold selection for a defined purpose; subgroup
performance once groups are large enough.</p>
<p><b>Reproducibility.</b> Code, data, tables and figures are in the <i>final_term_project</i> folder of
github.com/itzmubzy/dengue-symptom-exposure-analysis; its README lists the commands.</p>

<div class="references"><h2>7. References</h2><ol>
<li>World Health Organization. (2025). <i>Dengue and severe dengue: Fact sheet.</i>
https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue</li>
<li>Hasan, M. N., Rahman, M., Uddin, M., et al. (2025). The 2023 fatal dengue outbreak in Bangladesh highlights a
paradigm shift of geographical distribution of cases. <i>Epidemiology and Infection, 153</i>, e3.
https://doi.org/10.1017/S0950268824001791</li>
<li>Naim, M. N. I., &amp; Hasan, A. (2026). <i>Early detection of dengue infection using machine learning: A survey
dataset from Bangladesh</i> (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/t2h5528tc4.1 (CC BY 4.0)</li>
<li>Mann, H. B., &amp; Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger
than the other. <i>Annals of Mathematical Statistics, 18</i>(1), 50–60.</li>
<li>Newcombe, R. G. (1998). Interval estimation for the difference between independent proportions: Comparison of eleven
methods. <i>Statistics in Medicine, 17</i>(8), 873–890.</li>
<li>Holm, S. (1979). A simple sequentially rejective multiple test procedure. <i>Scandinavian Journal of Statistics,
6</i>(2), 65–70.</li>
<li>Breiman, L. (2001). Random forests. <i>Machine Learning, 45</i>(1), 5–32.</li>
<li>Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific
computing in Python. <i>Nature Methods, 17</i>, 261–272.</li>
<li>Seabold, S., &amp; Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python.
<i>Proceedings of the 9th Python in Science Conference</i>, 92–96.</li>
<li>Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python.
<i>Journal of Machine Learning Research, 12</i>, 2825–2830.</li>
<li>McKinney, W. (2010). Data structures for statistical computing in Python. <i>Proceedings of the 9th Python in
Science Conference</i>, 56–61.</li>
<li>Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. <i>Nature, 585</i>,
357–362.</li>
<li>Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. <i>Computing in Science &amp; Engineering, 9</i>(3),
90–95.</li>
<li>Waskom, M. L. (2021). seaborn: Statistical data visualization. <i>Journal of Open Source Software, 6</i>(60),
3021.</li>
<li>Phase I project repository. https://github.com/itzmubzy/dengue-symptom-exposure-analysis</li>
</ol>
<p><b>AI assistance.</b> Claude Code (Anthropic) was used to help write the analysis code and draft this report.</p>
</div></body></html>"""


def find_browser():
    candidates = [os.environ.get("BROWSER_PATH"),
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                  *(shutil.which(n) for n in ("msedge", "google-chrome", "chromium", "chromium-browser"))]
    for path in candidates:
        if path and Path(path).exists():
            return path
    raise SystemExit("No Edge/Chrome found. Set BROWSER_PATH to the browser executable.")


def print_pdf(html):
    REPORT.mkdir(exist_ok=True)
    source = REPORT / "report.html"
    source.write_text(html, encoding="utf-8")
    PDF.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([find_browser(), "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", "--allow-file-access-from-files",
                        f"--print-to-pdf={PDF}", source.as_uri()], check=True, timeout=180, capture_output=True)
    assert PDF.exists(), "The browser did not write the PDF"
    source.unlink()


def body_pages():
    pages = [page.extract_text() for page in PdfReader(PDF).pages]
    start = next(i for i, text in enumerate(pages) if re.search(r"7\.\s*References", text))
    return start, len(pages)


def update_readme():
    readme = ROOT / "README.md"
    context = "Demographics + exposure (RQ4)"
    lines = ["| Model | CV ROC AUC (mean ± SD) | Test accuracy | Test recall | Test specificity | Test ROC AUC |",
             "|---|---|---|---|---|---|"]
    for m in MODELS:
        name = f"**{m}** (final)" if m == final else m
        lines.append(f"| {name} | {cv[m]['roc_auc_mean']:.3f} ± {cv[m]['roc_auc_std']:.3f} | {test[m]['accuracy']:.3f} "
                     f"| {test[m]['recall']:.3f} | {test[m]['specificity']:.3f} | {test[m]['roc_auc']:.3f} |")
    lines += ["", "| Features available | CV ROC AUC (logistic regression) |", "|---|---|"]
    for group in ablation["group"].unique():
        lines.append(f"| {group} | {ablation_value(group, 'Logistic regression'):.3f} |")
    lines += ["", f"- **Statistics:** {R['tests']['significant']} of {R['tests']['total']} Phase I differences hold "
                  f"after Holm correction (not: {', '.join(R['tests']['not_significant']).lower()}).",
              f"- **Exposure:** adjusted odds ratio {odds('Household case (14 days): Yes (vs No)')} for a household case "
              f"and {odds('Stagnant water nearby: Yes (vs No)')} for stagnant water, yet demographics plus exposure "
              f"classify poorly (AUC {ablation_value(context, 'Logistic regression'):.3f}).",
              f"- **Outside Dhaka:** trained on Dhaka only, logistic regression scores AUC "
              f"{holdout.loc['Logistic regression', 'roc_auc']:.3f} on the other districts."]
    text = readme.read_text(encoding="utf-8")
    block = "<!-- results:start -->\n" + "\n".join(lines) + "\n<!-- results:end -->"
    text, count = re.subn(r"<!-- results:start -->.*<!-- results:end -->", lambda _: block, text, flags=re.S)
    assert count == 1, "README.md needs exactly one results block"
    readme.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    print_pdf(build_html())
    body, total = body_pages()
    print(f"{PDF.name}: {body} body pages + {total - body} reference page(s)")
    assert body <= MAX_PAGES, f"Report body is {body} pages; the limit is {MAX_PAGES}"
    update_readme()
    print("README results updated")
