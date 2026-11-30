"""Phase II logic: data preparation, group comparisons, modelling and evaluation."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, rankdata
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.formula.api import logit
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep

SEED = 42

PAIN = ["headache_severity", "retro_orbital_pain", "muscle_pain", "joint_pain"]
NUMERIC = ["age", "fever_days", "temp_f", *PAIN, "vomiting_per_day"]
SYMPTOMS = {
    "early_appetite_loss": "Appetite loss", "early_fatigue": "Fatigue / weakness", "early_nausea": "Nausea",
    "early_bleeding": "Bleeding", "early_rash": "Rash", "early_diarrhea": "Diarrhea",
    "early_chills": "Chills / shivering", "early_abdominal_pain": "Abdominal pain",
}
EXPOSURES = {
    "household_dengue_exposure_14d": "Household case (14 days)",
    "stagnant_water": "Stagnant water nearby",
    "ever_dengue": "Previous dengue",
}
# Feature groups follow the Phase I research questions
FEATURE_GROUPS = {
    "Demographics + exposure (RQ4)": ["age", "gender", "district_group", "area_type", *EXPOSURES],
    "Fever (RQ1)": ["fever_days", "temp_f"],
    "Early symptoms (RQ2)": list(SYMPTOMS),
    "Pain + vomiting (RQ3)": [*PAIN, "vomiting_per_day"],
}
FEATURE_GROUPS["All features"] = [c for group in list(FEATURE_GROUPS.values()) for c in group]

LABELS = {
    "age": "Age", "fever_days": "Fever duration (days)", "temp_f": "Maximum temperature (°F)",
    "headache_severity": "Headache score", "retro_orbital_pain": "Retro-orbital pain score",
    "muscle_pain": "Muscle pain score", "joint_pain": "Joint pain score", "vomiting_per_day": "Vomiting per day",
    "gender": "Gender", "district_group": "District (Dhaka / other)", "area_type": "Area type",
    **EXPOSURES, **SYMPTOMS,
}


# ---------------------------------------------------------------- data preparation

def english(label):
    """Keep the English part of a bilingual label: 'Male (পুরুষ)' -> 'Male'."""
    return str(label).split("(")[0].strip()


def clean(raw):
    """Reproduce the Phase I cleaning on a copy of the raw data."""
    df = raw.copy()
    df["district_original"] = df["district"]
    df["district"] = df["district"].str.strip().replace(
        {"gazipur": "Gazipur", "Munsiganj": "Munshiganj", "Chadpur": "Chandpur", "Kishorganj": "Kishoreganj"})
    df["outcome"] = df["dengue_result"].map(english).str.replace("Dengue ", "", regex=False)
    df["temp_f"] = pd.to_numeric(df["max_temperature_f"], errors="coerce")
    return df


def model_table(df, temp_range=(99, 107), merge_not_sure=False):
    """Return (X, y). Only row-wise rules here; anything learned from data lives in the pipeline."""
    X = pd.DataFrame(index=df.index)
    for col in ["gender", "area_type", *EXPOSURES, *SYMPTOMS]:
        X[col] = df[col].map(english)
    if merge_not_sure:
        X[list(EXPOSURES)] = X[list(EXPOSURES)].replace("Not sure", "No")
    X["district_group"] = np.where(df["district"] == "Dhaka", "Dhaka", "Other")
    X[["age", "fever_days", *PAIN, "vomiting_per_day"]] = df[["age", "fever_days", *PAIN, "vomiting_per_day"]]
    X["temp_f"] = df["temp_f"].where(df["temp_f"].between(*temp_range))
    y = (df["outcome"] == "Positive").astype(int).rename("positive")
    return X[FEATURE_GROUPS["All features"]], y


# ---------------------------------------------------------------- group comparisons (RQ5)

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

    # Numeric measures: Mann-Whitney U. Temperature keeps the Phase I 99-106 F window.
    for col in ["fever_days", "temp_f", *PAIN, "vomiting_per_day"]:
        values = df[col].where(df[col].between(99, 106)) if col == "temp_f" else df[col]
        a, b = values[pos].dropna().to_numpy(), values[~pos].dropna().to_numpy()
        boot = [rank_biserial(rng.choice(a, a.size), rng.choice(b, b.size)) for _ in range(n_boot)]
        rows.append({
            "variable": LABELS[col], "rq": "RQ3" if col in [*PAIN, "vomiting_per_day"] else "RQ1",
            "test": "Mann-Whitney U", "n": a.size + b.size, "positive": np.median(a), "negative": np.median(b),
            "difference": np.median(a) - np.median(b), "effect_name": "rank-biserial r",
            "effect": rank_biserial(a, b), "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
            "p": mannwhitneyu(a, b).pvalue,
        })

    def two_proportions(variable, rq, hit_a, hit_b):
        k1, n1, k2, n2 = int(hit_a.sum()), len(hit_a), int(hit_b.sum()), len(hit_b)
        table = np.array([[k1, n1 - k1], [k2, n2 - k2]])
        chi = chi2_contingency(table)
        small = chi.expected_freq.min() < 5
        low, high = confint_proportions_2indep(k1, n1, k2, n2, method="newcomb", compare="diff")
        diff = 100 * (k1 / n1 - k2 / n2)
        return {
            "variable": variable, "rq": rq, "test": "Fisher exact" if small else "Chi-square", "n": n1 + n2,
            "positive": 100 * k1 / n1, "negative": 100 * k2 / n2, "difference": diff,
            "effect_name": "risk difference (pp)", "effect": diff, "ci_low": 100 * low, "ci_high": 100 * high,
            "p": fisher_exact(table).pvalue if small else chi.pvalue,
        }

    # Symptoms: % answering Yes in positive vs negative participants
    for col, name in SYMPTOMS.items():
        yes = df[col].map(english) == "Yes"
        rows.append(two_proportions(name, "RQ2", yes[pos], yes[~pos]))

    # Exposures: % positive among Yes vs No ("Not sure" left out of this contrast).
    # Here the "positive" / "negative" columns hold the positive share of the Yes and No groups.
    for col, name in EXPOSURES.items():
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
    """Unpenalised logistic regression of the result on exposure and background variables only."""
    X, y = model_table(df)
    data = X[FEATURE_GROUPS["Demographics + exposure (RQ4)"]].assign(positive=y)
    terms = ["age", "C(gender)", "C(district_group)", "C(area_type)"]
    terms += [f"C({c}, Treatment('No'))" for c in EXPOSURES]
    fit = logit("positive ~ " + " + ".join(terms), data).fit(disp=False)
    ci = fit.conf_int()
    out = pd.DataFrame({"odds_ratio": np.exp(fit.params), "ci_low": np.exp(ci[0]),
                        "ci_high": np.exp(ci[1]), "p": fit.pvalues})
    return out.drop(index="Intercept")


# ---------------------------------------------------------------- modelling (RQ6-RQ8)

def numeric_columns(columns):
    return [c for c in columns if c in NUMERIC]


def make_pipeline(estimator, columns):
    numeric = numeric_columns(columns)
    categorical = [c for c in columns if c not in NUMERIC]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), categorical),
    ], verbose_feature_names_out=False)
    return Pipeline([("prep", prep), ("model", clone(estimator))])


def models():
    """name -> (estimator, grid searched inside the training folds)."""
    return {
        "Majority baseline": (DummyClassifier(strategy="prior"), {}),
        "Logistic regression": (LogisticRegression(max_iter=5000), {"model__C": [0.01, 0.1, 1, 10]}),
        "Decision tree": (DecisionTreeClassifier(random_state=SEED),
                          {"model__max_depth": [2, 3, 4, 5], "model__min_samples_leaf": [5, 20]}),
        "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED),
                          {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 5]}),
    }


def tuned(name, columns):
    """The pipeline for a model, wrapped in an inner 5-fold grid search when it has a grid."""
    estimator, grid = models()[name]
    pipe = make_pipeline(estimator, columns)
    if not grid:
        return pipe
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner)


def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def cv_scores(name, X, y, repeats=5):
    """Nested cross-validation: the grid search is refitted inside every outer fold."""
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    scores = cross_validate(tuned(name, list(X.columns)), X, y, cv=outer, n_jobs=-1,
                            scoring=["roc_auc", "balanced_accuracy", "accuracy"])
    return pd.DataFrame({k.removeprefix("test_"): v for k, v in scores.items() if k.startswith("test_")})


def choose_final(cv_auc, preferred="Logistic regression", tolerance=0.01):
    """Keep the interpretable model unless another beats it by more than the tolerance."""
    best = max(cv_auc, key=cv_auc.get)
    return preferred if cv_auc[best] - cv_auc[preferred] <= tolerance else best


def metrics(y, prob, threshold=0.5):
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
        "specificity": tn / (tn + fp), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob), "brier": brier_score_loss(y, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_ci(y, prob, names=("accuracy", "recall", "specificity", "roc_auc"), n_boot=2000):
    """Percentile 95% intervals from resampling the test rows."""
    rng = np.random.default_rng(SEED)
    y, prob = np.asarray(y), np.asarray(prob)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            draws.append(metrics(y[i], prob[i]))
    draws = pd.DataFrame(draws)[list(names)]
    return draws.quantile([0.025, 0.975]).T.set_axis(["ci_low", "ci_high"], axis=1)


def odds_ratios(fitted, X, y, n_boot=500):
    """Odds ratios of the penalised logistic pipeline, with bootstrap intervals (refit on resampled rows).

    Numeric features are standardised, so their ratio is per one standard deviation.
    """
    names = list(fitted.named_steps["prep"].get_feature_names_out())
    # Columns with 3+ levels keep every dummy, so express each level relative to a reference level
    references = {f"{c}_{ref}": c for c, ref in [*((c, "No") for c in EXPOSURES),
                                                 ("area_type", "City Corporation / Urban Area")]
                  if f"{c}_{ref}" in names}

    def coefficients(model):
        coef = pd.Series(model.named_steps["model"].coef_[0], model.named_steps["prep"].get_feature_names_out())
        for ref, column in references.items():
            levels = [n for n in coef.index if n.startswith(column + "_")]
            # A resample without "Not sure" makes the column binary, and the encoder then drops the reference itself
            coef[levels] = coef[levels] - coef.get(ref, 0.0)
        return coef.drop(list(references), errors="ignore")

    point = coefficients(fitted)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        refit = clone(fitted).fit(X.iloc[i], y.iloc[i])
        draws.append(coefficients(refit).reindex(point.index))  # a rare level can be absent from a resample
    draws = pd.DataFrame(draws)
    return pd.DataFrame({"odds_ratio": np.exp(point), "ci_low": np.exp(draws.quantile(0.025)),
                         "ci_high": np.exp(draws.quantile(0.975))}, index=point.index)
