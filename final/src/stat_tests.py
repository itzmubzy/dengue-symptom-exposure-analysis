"""RQ5: do the Phase I group differences hold up under a test, and how large are they?

Ported from the earlier final-term draft (unchanged logic). Input is the cleaned frame from
`dengue_pipeline.clean_data` (it needs the raw columns, `outcome` and `temp_f`).
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, rankdata
from statsmodels.formula.api import logit
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep

from .dengue_pipeline import PAIN_COLS, SEED, SYMPTOM_COLS, english

EXPOSURES = {"household_dengue_exposure_14d": "Household case (14 days)", "stagnant_water": "Stagnant water nearby",
             "ever_dengue": "Previous dengue"}
LABELS = {"fever_days": "Fever duration (days)", "temp_f": "Maximum temperature (°F)", "headache_severity": "Headache score",
          "retro_orbital_pain": "Retro-orbital pain score", "muscle_pain": "Muscle pain score", "joint_pain": "Joint pain score",
          "vomiting_per_day": "Vomiting per day", "early_appetite_loss": "Appetite loss", "early_fatigue": "Fatigue / weakness",
          "early_nausea": "Nausea", "early_bleeding": "Bleeding", "early_rash": "Rash", "early_diarrhea": "Diarrhea",
          "early_chills": "Chills / shivering", "early_abdominal_pain": "Abdominal pain"}


def rank_biserial(a, b):
    """P(a > b) - P(a < b); positive means group a tends to be higher."""
    ranks = rankdata(np.concatenate([a, b]))
    u = ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2
    return float(2 * u / (len(a) * len(b)) - 1)


def compare_groups(df, n_boot=2000):
    """One test per Phase I comparison, with an effect size, a 95% CI and Holm-adjusted p-values."""
    rng = np.random.default_rng(SEED)
    pos = df["outcome"] == "Positive"
    rows = []
    for col in ["fever_days", "temp_f", *PAIN_COLS, "vomiting_per_day"]:   # numeric: Mann-Whitney U, temperature keeps 99-106 F
        values = df[col].where(df[col].between(99, 106)) if col == "temp_f" else df[col]
        a, b = values[pos].dropna().to_numpy(), values[~pos].dropna().to_numpy()
        boot = [rank_biserial(rng.choice(a, a.size), rng.choice(b, b.size)) for _ in range(n_boot)]
        rows.append({"variable": LABELS[col], "rq": "RQ3" if col in [*PAIN_COLS, "vomiting_per_day"] else "RQ1",
                     "test": "Mann-Whitney U", "n": a.size + b.size, "positive": np.median(a), "negative": np.median(b),
                     "difference": np.median(a) - np.median(b), "effect_name": "rank-biserial r", "effect": rank_biserial(a, b),
                     "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975), "p": mannwhitneyu(a, b).pvalue})

    def two_proportions(variable, rq, hit_a, hit_b):
        k1, n1, k2, n2 = int(hit_a.sum()), len(hit_a), int(hit_b.sum()), len(hit_b)
        table = np.array([[k1, n1 - k1], [k2, n2 - k2]])
        chi = chi2_contingency(table)
        small = chi.expected_freq.min() < 5
        low, high = confint_proportions_2indep(k1, n1, k2, n2, method="newcomb", compare="diff")
        diff = 100 * (k1 / n1 - k2 / n2)
        return {"variable": variable, "rq": rq, "test": "Fisher exact" if small else "Chi-square", "n": n1 + n2,
                "positive": 100 * k1 / n1, "negative": 100 * k2 / n2, "difference": diff, "effect_name": "risk difference (pp)",
                "effect": diff, "ci_low": 100 * low, "ci_high": 100 * high, "p": fisher_exact(table).pvalue if small else chi.pvalue}

    for col in SYMPTOM_COLS:                                   # symptoms: % answering Yes, positive vs negative
        yes = df[col].map(english) == "Yes"
        rows.append(two_proportions(LABELS[col], "RQ2", yes[pos], yes[~pos]))
    for col, name in EXPOSURES.items():                        # exposures: % positive among Yes vs No ("Not sure" left out)
        answer = df[col].map(english)
        rows.append(two_proportions(name, "RQ4", pos[answer == "Yes"], pos[answer == "No"]))

    table = pd.crosstab(df["area_type"], df["outcome"])
    chi = chi2_contingency(table)
    v = float(np.sqrt(chi.statistic / (len(df) * (min(table.shape) - 1))))
    rows.append({"variable": "Area type (3 groups)", "rq": "RQ4", "test": "Chi-square", "n": len(df),
                 "effect_name": "Cramer's V", "effect": v, "p": chi.pvalue})
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p"], method="holm")[1]
    return out


def adjusted_exposure_odds(df):
    """Unpenalised logistic regression of the result on exposure and background variables only (no symptoms)."""
    data = pd.DataFrame({"positive": (df["outcome"] == "Positive").astype(int), "age": df["age"],
                         "gender": df["gender"].map(english), "district_group": np.where(df["district"] == "Dhaka", "Dhaka", "Other"),
                         "area_type": df["area_type"].map(english), **{c: df[c].map(english) for c in EXPOSURES}})
    terms = ["age", "C(gender)", "C(district_group)", "C(area_type)"] + [f"C({c}, Treatment('No'))" for c in EXPOSURES]
    fit = logit("positive ~ " + " + ".join(terms), data).fit(disp=False)
    ci = fit.conf_int()
    out = pd.DataFrame({"odds_ratio": np.exp(fit.params), "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]), "p": fit.pvalues})
    return out.drop(index="Intercept")
