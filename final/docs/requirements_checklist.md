# Final-term requirements check (BDS3106 Phase II)

Status: **Met** = evidence exists in this folder. **Open** = needs the team.

| Requirement | Status | Evidence |
|---|---|---|
| Report, at most 7 pages excluding references | Met | `report/Dengue_Final_Term_Report.pdf`: 5 body pages + 1 reference page (checked by `src/build_report.py`) |
| Sections 1 Introduction to 7 References, in order | Met | Same PDF |
| Extension of the Phase I problem, with objective | Met | Report section 1; RQ5 (statistical tests) and classification |
| Raw and cleaned datasets | Met | `data/raw/`, `data/Dengue_working_copy.csv`, `data/processed/dengue_model_ready.csv` |
| Data and feature preparation | Met | Notebook sections on cleaning and preprocessing; `src/dengue_pipeline.py` |
| EDA and visualisations | Met | `outputs/figures/` (21 figures), notebook, the web dashboard |
| Python implementation, reproducible | Met | `notebooks/Dengue_Final_Analysis.ipynb` (71 cells, runs clean), `src/`, `requirements.txt`, `tests/` (2 pass) |
| Evaluation with several metrics | Met | Accuracy, precision, recall, F1, AUC, MAE, MSE, RMSE; bootstrap intervals; majority baseline |
| Interpretation and limitations | Met | Report sections 5 and 6 |
| Source code submitted | Met | `src/`, `app/app.py`, `web/` |
| Report numbers match the code | Met | `build_report.py` reads them from `outputs/tables`; none are typed by hand |
| Presentation on 21 Dec, all members | Open | No slides by choice. `docs/viva_notes.md` has short answers; the live demo is the web page |
| Individual viva | Open | Each member must be able to explain the whole project |
| Team and individual contributions | Open | Not recorded; left blank on purpose in `README.md` so nobody is credited for work they did not do |
| Acknowledge resources and AI help | Open | README and report cite Claude Code; confirm this against the course policy |

Not claimed: the report layout was checked from extracted text and image counts, not by looking at rendered pages. Open the PDF once before submitting.
