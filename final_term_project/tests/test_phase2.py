"""Assert-based checks for src/phase2.py.  Run:  python tests/test_phase2.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import phase2 as p2

raw = pd.read_csv(ROOT / "data" / "raw" / "Dengue_Raw_Research_Data_v1.csv")
raw_before = raw.copy()
clean = p2.clean(raw)
X, y = p2.model_table(clean)


def test_cleaning_matches_phase_one():
    pd.testing.assert_frame_equal(raw, raw_before)
    assert len(clean) == 1018
    assert clean["district"].nunique() == 18
    assert (clean["district"] != clean["district_original"]).sum() == 300
    assert clean["temp_f"].between(99, 106).sum() == 1002


def test_model_table_has_no_leakage_columns():
    assert sorted(X.columns) == sorted(p2.FEATURE_GROUPS["All features"])
    banned = {"dengue_result", "outcome", "district", "district_original", "max_temperature_f"}
    assert not banned & set(X.columns)
    assert y.sum() == 630 and len(y) == 1018


def test_temperature_validity_and_missing_left_for_the_pipeline():
    # 12 blanks, the text entry and the 8 F value are missing; both 107 F values are kept
    assert X["temp_f"].isna().sum() == 14
    assert (X["temp_f"] == 107).sum() == 2
    assert p2.model_table(clean, temp_range=(99, 106))[0]["temp_f"].isna().sum() == 16


def test_not_sure_is_kept_unless_asked():
    assert (X["stagnant_water"] == "Not sure").sum() == 98
    merged = p2.model_table(clean, merge_not_sure=True)[0]
    assert "Not sure" not in set(merged["stagnant_water"])
    assert (merged["stagnant_water"] == "No").sum() == 173 + 98


def test_rank_biserial_sign():
    assert p2.rank_biserial([5, 6, 7], [1, 2, 3]) == 1.0
    assert p2.rank_biserial([1, 2, 3], [5, 6, 7]) == -1.0
    assert p2.rank_biserial([1, 2], [1, 2]) == 0.0


def test_statistics_reproduce_phase_one_and_apply_holm():
    table = p2.compare_groups(clean).set_index("variable")
    assert len(table) == 19
    assert round(table.loc["Appetite loss", "difference"], 2) == 69.31
    assert round(table.loc["Household case (14 days)", "difference"], 2) == 11.41  # 174/247 - 451/764
    assert table.loc["Household case (14 days)", "n"] == 247 + 764
    assert (table["p_holm"] >= table["p"]).all() and (table["p_holm"] <= 1).all()
    with_ci = table.dropna(subset=["ci_low"])
    assert len(with_ci) == 18  # every row except the three-group area comparison
    assert with_ci["effect"].between(with_ci["ci_low"], with_ci["ci_high"]).all()


def test_pipeline_learns_imputation_from_training_rows_only():
    train = X.iloc[:600]
    pipe = p2.make_pipeline(p2.models()["Logistic regression"][0], list(X.columns))
    pipe.fit(train, y.iloc[:600])
    imputer = pipe.named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    position = p2.numeric_columns(list(X.columns)).index("temp_f")
    assert imputer.statistics_[position] == np.nanmedian(train["temp_f"])


def test_split_is_stratified_and_disjoint():
    X_train, X_test, y_train, y_test = p2.split(X, y)
    assert len(X_test) == 204 and not set(X_train.index) & set(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_metrics_on_a_known_case():
    m = p2.metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]))
    assert m["accuracy"] == 0.5 and m["recall"] == 0.5 and m["specificity"] == 0.5
    assert m["roc_auc"] == 0.75


def test_final_model_rule():
    assert p2.choose_final({"Logistic regression": 0.985, "Random forest": 0.990}) == "Logistic regression"
    assert p2.choose_final({"Logistic regression": 0.950, "Random forest": 0.990}) == "Random forest"


def test_odds_ratios_use_a_reference_level():
    pipe = p2.make_pipeline(p2.models()["Logistic regression"][0], list(X.columns)).fit(X, y)
    odds = p2.odds_ratios(pipe, X, y, n_boot=20)
    assert "stagnant_water_No" not in odds.index and "area_type_City Corporation / Urban Area" not in odds.index
    coef = dict(zip(pipe.named_steps["prep"].get_feature_names_out(), pipe.named_steps["model"].coef_[0]))
    expected = np.exp(coef["stagnant_water_Yes"] - coef["stagnant_water_No"])
    assert np.isclose(odds.loc["stagnant_water_Yes", "odds_ratio"], expected)


def test_odds_ratios_survive_a_resample_without_a_rare_level():
    # 7 "Not sure" household answers: some of 500 resamples contain none of them
    pipe = p2.make_pipeline(p2.models()["Logistic regression"][0], ["household_dengue_exposure_14d"])
    rows = pd.concat([X.index[X["household_dengue_exposure_14d"] != "Not sure"].to_series().iloc[:60],
                      X.index[X["household_dengue_exposure_14d"] == "Not sure"].to_series().iloc[:1]])
    part, label = X.loc[rows, ["household_dengue_exposure_14d"]], y.loc[rows]
    odds = p2.odds_ratios(pipe.fit(part, label), part, label, n_boot=20)
    assert "household_dengue_exposure_14d_Yes" in odds.index


if __name__ == "__main__":
    tests = [f for n, f in list(globals().items()) if n.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"{len(tests)} tests passed")
