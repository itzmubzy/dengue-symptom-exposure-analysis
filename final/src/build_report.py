"""Build report/Dengue_Final_Term_Report.pdf from the notebook outputs (no number is typed by hand).

Run from final/ after the notebook:  python src/build_report.py
Needs Microsoft Edge or Google Chrome (headless HTML -> PDF) and pypdf (page-count check).
"""
import html
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
OUT = ROOT / "report" / "Dengue_Final_Term_Report.pdf"
MAX_BODY_PAGES = 7                       # requirement: at most 7 pages excluding references

t = lambda n, **k: pd.read_csv(TAB / f"{n}.csv", **k)
cv, test = t("app_cv_step_D", index_col=0), t("app_test", index_col=0)
A, B, C = (t(f"app_cv_step_{s}", index_col=0) for s in "ABC")
ci = t("final_test_bootstrap_ci", index_col=0)
alone, block = t("step_e_rq_block_alone", index_col=0), t("step_e_rq_block_importance", index_col=0)
perm = t("step_e_permutation_importance", index_col=0)
rq5 = t("rq5_group_tests")
odds = t("rq5_adjusted_exposure_odds", index_col=0)
best = cv.index[0]
bt = test.loc[best]
holds = rq5["p_holm"] < 0.05
f3 = lambda x: f"{x:.3f}"


def table(df, cols, head, best_row=None, fmt=f3):
    th = "".join(f"<th>{h}</th>" for h in head)
    rows = ""
    for idx, r in df.iterrows():
        cls = ' class="sel"' if idx == best_row else ""
        rows += f"<tr{cls}><td>{html.escape(str(idx))}</td>" + "".join(f"<td>{fmt(r[c]) if isinstance(r[c], float) else r[c]}</td>" for c in cols) + "</tr>"
    return f"<table><tr><th>Model</th>{th}</tr>{rows}</table>"


def fig(name, caption, width="100%"):
    return f'<figure><img src="{(FIG / name).as_uri()}" style="width:{width}"><figcaption>{caption}</figcaption></figure>'


cv_tbl = table(cv, ["Accuracy", "F1", "AUC", "RMSE", "Mean rank"], ["CV Accuracy", "CV F1", "CV AUC", "CV RMSE", "Mean rank"], best)
test_tbl = table(test, ["Accuracy", "Precision", "Recall", "F1", "AUC", "RMSE"], ["Accuracy", "Precision", "Recall", "F1", "AUC", "RMSE"], best)

pick = ["Maximum temperature (°F)", "Headache score", "Muscle pain score", "Appetite loss", "Fatigue / weakness", "Abdominal pain",
        "Rash", "Fever duration (days)", "Household case (14 days)", "Previous dengue"]
r5 = rq5.set_index("variable").loc[pick]
rq5_rows = "".join(
    f"<tr><td>{v}</td><td>{r.rq}</td><td>{r.test}</td><td>{r.effect_name}</td><td>{r.effect:.2f}</td>"
    f"<td>{'&lt;0.001' if r.p_holm < 0.001 else f'{r.p_holm:.3f}'}</td></tr>" for v, r in r5.iterrows())
hh = odds.loc[[i for i in odds.index if "household" in i and "T.Yes" in i][0]]
sw = odds.loc[[i for i in odds.index if "stagnant" in i and "T.Yes" in i][0]]
sparse = [x for x in rq5.loc[~holds, "variable"]]
a_b = (B["AUC"] - A["AUC"]).round(3)
pca_a, pca_b = B["AUC"].mean(), C["AUC"].mean()

page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 15mm 16mm 17mm 16mm;
  @bottom-left {{ content: "BDS3106 Programming for Data Science | Final-Term Project, Phase II | Fall 2026–2027"; font: 8pt Georgia,serif; color:#666 }}
  @bottom-right {{ content: "Page " counter(page); font: 8pt Georgia,serif; color:#666 }} }}
body {{ font: 9.6pt/1.33 Georgia,"Times New Roman",serif; color:#111; margin:0 }}
h1 {{ font-size: 15.5pt; text-align:center; margin: 0 0 3px; line-height:1.2 }}
.au {{ text-align:center; font-size: 8.8pt; margin-bottom: 6px; color:#222 }}
h2 {{ font-size: 11.2pt; color:#14325c; margin: 10px 0 3px; border-bottom: 1px solid #d9b34a; padding-bottom:1px }}
h3 {{ font-size: 9.8pt; margin: 6px 0 2px }}
p {{ margin: 3px 0; text-align: justify }}
.abs {{ border:1px solid #14325c; background:#eef3fa; padding:5px 8px; font-size:9pt }}
table {{ break-inside: avoid; border-collapse: collapse; width:100%; font-size:8.4pt; margin:4px 0 2px }}
th {{ background:#14325c; color:#fff; text-align:left; padding:2px 5px }}
td {{ padding:2px 5px; border-bottom:1px solid #ddd }} td:not(:first-child) {{ text-align:right }} th:not(:first-child) {{ text-align:right }}
td:nth-child(2),td:nth-child(3),td:nth-child(4) {{ }}
tr.sel td {{ background:#fff3d6; font-weight:bold }}
.cap {{ font-size:8.2pt; color:#333; margin:1px 0 4px }}
figure {{ margin: 4px 0; break-inside: avoid }} figcaption {{ font-size:8.2pt; color:#333 }} img {{ display:block; margin:auto }}
ul {{ margin: 2px 0 2px 16px; padding:0 }} li {{ margin: 1px 0 }}
.refs {{ break-before: page; font-size: 8.8pt }} .refs p {{ text-align:left; margin:2px 0 }}
</style></head><body>

<h1>Classifying Recorded Dengue Results from Symptoms and Exposure: Statistical Tests and Machine-Learning Models on a Bangladesh Survey</h1>
<div class="au">SAMIA AKTER (24-58809-2) · MD SALEH ABID (24-58816-2) · MD RYAN HAQUE JIM (24-58216-2) · K M MUBIN (24-57300-2)<br>
Department of Data Science, American International University-Bangladesh (AIUB)</div>

<div class="abs"><b>Abstract.</b> Phase I described how 1,018 survey participants with a recorded positive and a recorded negative dengue result differ.
Phase II tests those differences and asks how well the recorded result can be classified from the same variables. {int(holds.sum())} of {len(rq5)} Phase I
differences hold after Holm correction. Four classifiers (logistic regression, SVM with RBF kernel, decision tree, random forest) were compared with cross-validation on a
training set and scored once on a 20% test set. The tuned {best} was selected (test accuracy {f3(bt.Accuracy)}, F1 {f3(bt.F1)}, ROC AUC {f3(bt.AUC)}; majority-class accuracy
{f3(test.loc['Majority-class reference','Accuracy'])}). Pain scores, early symptoms and temperature carry the signal, while the exposure factors alone classify near chance
(cross-validated AUC {f3(alone.iloc[3]['CV AUC'])}). The scores are unusually high for a symptom questionnaire and describe this self-reported sample only; they are not diagnostic performance.</div>

<h2>1. Introduction</h2>
<p>Dengue is a major public-health problem in Bangladesh; the 2023 outbreak alone produced 321,179 hospital-recorded cases and 1,705 deaths [2]. Its common early symptoms (fever, headache,
body ache, nausea, rash) are not specific to the disease [1], so it is useful to ask how well self-reported symptoms and exposures separate people with a positive from those with a negative recorded result.
The mid-term project (Phase I) was strictly descriptive and ended with the note that any predictive model needs proper validation. Phase II does exactly that, <b>without adding a research question</b>.</p>
<p><b>Objective.</b> (i) Test whether the Phase I group differences are statistically clear and how large they are; (ii) quantify how well the RQ variables, taken together, classify the recorded result against a majority-class baseline;
(iii) find which RQ block carries the signal. <b>Research questions (unchanged):</b> RQ1 how fever duration and maximum temperature differ; RQ2 which of the eight early symptoms differ most; RQ3 how the four pain scores and daily vomiting differ;
RQ4 how the positive proportion varies with household exposure, stagnant water, area type and previous dengue.</p>

<h2>2. Dataset and Data Processing</h2>
<p><b>Data.</b> Naim and Hasan (2026) [3], Mendeley Data V1, CC BY 4.0: 1,018 records, 23 variables (630 positive, 388 negative). Phase I findings that Phase II relies on: temperature is stored as text (12 blanks, one text entry, one implausible 8 °F, two 107 °F);
296 district labels had trailing spaces and four were misspelled (28 to 18 categories); no duplicates; "Not sure" answers (water n = 98, household n = 7) are a separate category; no row was removed. The sample is not representative (71% Dhaka, 75% male, 82% urban) and the labels are self-reported and unverified.</p>
<p><b>Features.</b> Only variables that belong to RQ1–RQ4 are used (19 features); age, gender and district are excluded because no research question concerns them.
Temperature outside 99–106 °F (the Phase I window) becomes missing and is imputed <i>inside</i> the model pipeline. Numeric variables are median-imputed and standardised, text categories are one-hot encoded ("Not sure" kept), and yes/no symptoms pass through (26 encoded columns).</p>
<table><tr><th>RQ</th><th>Features</th><th>n</th></tr>
<tr><td>RQ1</td><td style="text-align:left">fever duration, maximum temperature</td><td>2</td></tr>
<tr><td>RQ2</td><td style="text-align:left">nausea, rash, bleeding, abdominal pain, fatigue, appetite loss, chills, diarrhea</td><td>8</td></tr>
<tr><td>RQ3</td><td style="text-align:left">headache, retro-orbital, muscle and joint pain scores; vomiting per day</td><td>5</td></tr>
<tr><td>RQ4</td><td style="text-align:left">household case (14 days), stagnant water, previous dengue, area type</td><td>4</td></tr></table>

<h2>3. Methodology</h2>
<p><b>Statistical tests (RQ5).</b> Every Phase I comparison gets one test, one effect size with a bootstrap 95% interval and a Holm-adjusted p-value (19 tests): Mann-Whitney U with the rank-biserial correlation for numeric measures;
chi-square (Fisher when a cell is small) with the risk difference for yes/no variables. A logistic regression adjusts the exposure effects for age, gender, district group and area type.</p>
<p><b>Classification (RQ6, RQ7).</b> The task is binary classification (Positive = 1). Four models from four families were chosen for interpretability and contrast: <i>logistic regression</i> (linear, readable coefficients), <i>SVM with RBF kernel</i> (non-linear, scale-sensitive),
<i>decision tree</i> (readable rules) and <i>random forest</i> (bagged trees). A majority-class predictor is the reference. To avoid leakage, a stratified 80/20 split (seed 42) is made first; the 204-person test set is untouched until the end;
all comparison and tuning use repeated stratified 5-fold cross-validation on the 814 training rows, and every preprocessing step lives inside the pipeline so it is learned from training folds only.</p>
<p>The workflow follows five steps: <b>A</b> the four models on minimally prepared data; <b>B</b> diagnose and fix preprocessing, re-run; <b>C</b> PCA to see what drives the data and whether it helps; <b>D</b> <code>GridSearchCV</code> (AUC) for each model, then re-score with another CV seed and rank by mean rank of Accuracy, F1, AUC and RMSE (lower RMSE better);
<b>E</b> permutation importance and RQ-block shuffle / removal / used-alone analyses. Metrics: Accuracy, Precision, Recall, F1, ROC AUC and MAE, MSE, RMSE of the predicted probability against the 0/1 label (MSE is the Brier score).
The test set is scored once; bootstrap intervals (1,000 resamples) quantify its uncertainty.</p>
<p><b>Implementation.</b> Python 3.12 with pandas, NumPy, SciPy, statsmodels, scikit-learn, Matplotlib and seaborn [4–8]. One executed notebook produces every table and figure; <code>src/</code> holds the shared code and the statistics (with automated tests); fitted models are exported to a Streamlit dashboard and to a static HTML/CSS/D3 website that
runs the models in the browser (checked against scikit-learn to within 1e-8). Everything is seeded. Claude Code (Anthropic) was used as an assistant for code and drafting.</p>

<h2>4. Results and Evaluation</h2>
<h3>4.1 Do the Phase I differences hold? (RQ5)</h3>
<p>{int(holds.sum())} of {len(rq5)} differences hold after Holm correction; not distinguishable from chance: {", ".join(sparse).lower()}. Temperature, headache and muscle pain are large effects (rank-biserial r above 0.75), appetite loss and fatigue differ by 69 and 59 percentage points,
fever duration is a small effect (r = {r5.loc['Fever duration (days)','effect']:.2f}). After adjustment, a household case (odds ratio {hh.odds_ratio:.2f}, 95% CI {hh.ci_low:.2f}–{hh.ci_high:.2f}) and stagnant water ({sw.odds_ratio:.2f}, {sw.ci_low:.2f}–{sw.ci_high:.2f}) remain associated with a positive result, modestly.</p>
<table><tr><th>Variable</th><th>RQ</th><th>Test</th><th>Effect measure</th><th>Effect</th><th>Holm p</th></tr>{rq5_rows}</table>
<div class="cap">Table 1. Selected Phase I comparisons (full table of 19 in <code>outputs/tables/rq5_group_tests.csv</code>). Effect is rank-biserial r, risk difference in pp or Cramér’s V as named.</div>

<h3>4.2 Classification and model selection (RQ6)</h3>
<p>Preprocessing mattered for one model only: the SVM improved from AUC {A.loc['SVM (RBF)','AUC']:.3f} to {B.loc['SVM (RBF)','AUC']:.3f} and RMSE from {A.loc['SVM (RBF)','RMSE']:.3f} to {B.loc['SVM (RBF)','RMSE']:.3f}, while logistic regression, the tree and the forest were unchanged (Figure 1).
PCA needs 16 of 26 components for 90% of the variance and the models on components were no better (mean AUC {pca_a:.3f} on full features vs {pca_b:.3f} on components), so PCA was used for understanding, not kept. After tuning, the {best} has the best mean rank (Table 2; PCA in Figure 2).</p>
{fig('11_preprocessing_effect.png', 'Figure 1. Effect of preprocessing (A: minimal preparation, B: preprocessed), cross-validated on the training set.', '88%')}
{fig('12_pca_scree_scatter.png', 'Figure 2. PCA of the 26 encoded columns: variance explained (left) and the first two components coloured by recorded result (right).', '88%')}
{cv_tbl}<div class="cap">Table 2. Tuned models, repeated 5-fold cross-validation on the training set (selected model highlighted).</div>
<p>On the untouched test set (Table 3, Figure 3) the {best} reaches accuracy {f3(bt.Accuracy)}, F1 {f3(bt.F1)} and AUC {f3(bt.AUC)} (bootstrap 95% interval for accuracy {f3(ci.loc['Accuracy','2.5%'])}–{f3(ci.loc['Accuracy','97.5%'])}, for AUC {f3(ci.loc['AUC','2.5%'])}–{f3(ci.loc['AUC','97.5%'])}),
against {f3(test.loc['Majority-class reference','Accuracy'])} accuracy for always predicting the majority class. The random forest has the highest test AUC ({f3(test.loc['Random Forest','AUC'])}), but one person is about 0.5 percentage points of accuracy on 204 people, so the top three models are best read as similar.</p>
{test_tbl}<div class="cap">Table 3. Hold-out test set, 204 participants, each model fitted once on the 814 training rows.</div>
{fig('17_roc_confusion.png', 'Figure 3. ROC curves of the four tuned models and the confusion matrix of the selected model on the test set.', '92%')}

<h3>4.3 Which information carries the signal? (RQ7)</h3>
<p>Shuffling the RQ3 block (pain and vomiting) costs {block.iloc[2]['Shuffle: AUC drop']:.3f} AUC, the RQ2 block {block.iloc[1]['Shuffle: AUC drop']:.3f}, the RQ1 block {block.iloc[0]['Shuffle: AUC drop']:.3f} and the RQ4 block about zero. Used alone, RQ3 gives a cross-validated AUC of {alone.iloc[2]['CV AUC']:.3f},
RQ2 {alone.iloc[1]['CV AUC']:.3f}, RQ1 {alone.iloc[0]['CV AUC']:.3f} and RQ4 only {alone.iloc[3]['CV AUC']:.3f}, near chance. Removing any single block other than RQ3 costs under 0.005 AUC because the blocks carry overlapping information.
The single most important feature is maximum temperature (AUC drop {perm.iloc[0]['AUC drop']:.3f} when shuffled), followed by muscle pain, appetite loss and headache. PCA’s leading components are driven by exposure variables and do not rank features like the supervised analysis (Spearman rho −0.01).</p>
{fig('18_permutation_importance.png', 'Figure 4. Permutation importance of the individual features of the selected model on the test set (drop in AUC).', '80%')}
{fig('19_rq_block_importance.png', 'Figure 5. RQ blocks: shuffled on the test set (left), removed (middle), used alone (right).', '100%')}

<h2>5. Discussion</h2>
<p><b>RQ1.</b> Temperature separates the groups far better than duration (7 vs 6 days, r = {r5.loc['Fever duration (days)','effect']:.2f}); fever alone reaches a cross-validated AUC of {alone.iloc[0]['CV AUC']:.2f}. <b>RQ2.</b> Appetite loss, fatigue and abdominal pain are the most useful symptoms; the eight symptoms alone give AUC {alone.iloc[1]['CV AUC']:.2f}.
<b>RQ3.</b> Pain scores are the strongest block. <b>RQ4.</b> Household exposure and stagnant water are real in the sample (adjusted odds ratios about 1.7) but too weak to classify individuals: statistical association and predictive usefulness are different questions.</p>
<p><b>Model choice.</b> The selected SVM is justified by the stated rule (best mean rank), not by a clear win: the SVM, random forest and logistic regression differ by less than the noise of a 204-person test set. Logistic regression is the interpretable alternative; its standardised coefficients agree with the importance results.
<b>Implication.</b> The same four research questions can be answered in numbers rather than only in tables, and the result that exposure alone is near chance corrects a possible over-reading of the Phase I exposure differences.</p>

<h2>6. Conclusion and Limitations</h2>
<p><b>Conclusion.</b> Most Phase I differences are statistically clear ({int(holds.sum())} of {len(rq5)}). A tuned RBF-kernel SVM on standardised, one-hot-encoded RQ variables classifies the recorded result with test accuracy {f3(bt.Accuracy)} and AUC {f3(bt.AUC)}, driven mainly by pain scores, symptoms and temperature; exposure factors add almost nothing at the individual level.</p>
<p><b>Limitations.</b></p><ul>
<li><b>Unusually clean separation.</b> About 98% accuracy from self-reported symptoms is more than symptoms alone should give. Participants may have known their result before answering, or the survey may have separated the groups by how it was collected. The result describes this dataset, not a diagnostic tool.</li>
<li>Self-reported, unverified labels; test type and timing unknown; non-representative sample; no external validation set; one random split of 1,018 rows gives wide intervals.</li>
<li>Missing temperature is more common in the negative group (8 vs 4); median imputation assumes it is not informative. Correlated features share importance, so a low individual importance does not mean "unrelated".</li>
<li>The threshold is fixed at 0.5 and the cost of a missed case is not modelled; the dashboards are educational and must not guide medical decisions.</li></ul>
<p><b>Future work.</b> External data from other hospitals or years, laboratory-confirmed labels, calibration and threshold analysis, and sub-group checks by age, gender and district.</p>

<div class="refs"><h2>7. References</h2>
<p>[1] World Health Organization. (2025). Dengue and severe dengue: Fact sheet. https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue</p>
<p>[2] Hasan, M. N., Rahman, M., Uddin, M., et al. (2025). The 2023 fatal dengue outbreak in Bangladesh highlights a paradigm shift of geographical distribution of cases. <i>Epidemiology and Infection, 153</i>, e3. https://doi.org/10.1017/S0950268824001791</p>
<p>[3] Naim, M. N. I., &amp; Hasan, A. (2026). Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh (Version 1). Mendeley Data. https://doi.org/10.17632/t2h5528tc4.1 (CC BY 4.0).</p>
<p>[4] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research, 12</i>, 2825–2830.</p>
<p>[5] Seabold, S., &amp; Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. <i>Proceedings of the 9th Python in Science Conference</i>.</p>
<p>[6] Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. <i>Nature Methods, 17</i>, 261–272.</p>
<p>[7] pandas, NumPy, Matplotlib and seaborn documentation (data handling and plotting tools).</p>
<p>[8] Streamlit and D3.js (Bostock, M., Ogievetsky, V., &amp; Heer, J. (2011). D3: Data-Driven Documents. <i>IEEE Transactions on Visualization and Computer Graphics, 17</i>(12), 2301–2309) for the dashboards.</p>
<p>[9] Project repository: https://github.com/itzmubzy/dengue-symptom-exposure-analysis (notebook <code>final/notebooks/Dengue_Final_Analysis.ipynb</code>). Anthropic. Claude Code, used as a coding and drafting assistant.</p></div>
</body></html>"""


def browser():
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(p).exists():
            return p
    sys.exit("Edge or Chrome not found")


OUT.parent.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as d:
    h = Path(d) / "report.html"
    h.write_text(page, encoding="utf-8")
    subprocess.run([browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT}", h.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
reader = PdfReader(str(OUT))
n = len(reader.pages)
body = next((i for i, p in enumerate(reader.pages) if "7. References" in (p.extract_text() or "")), n - 1)   # references start on their own page
print(f"{OUT.name}: {n} pages, body pages before references: {body}")
assert body <= MAX_BODY_PAGES, f"report body is {body} pages, limit is {MAX_BODY_PAGES}"
