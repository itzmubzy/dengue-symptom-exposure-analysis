"""Run from final/:  python tests/test_stat_tests.py"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dengue_pipeline import clean_data  # noqa: E402
from src.stat_tests import adjusted_exposure_odds, compare_groups, rank_biserial  # noqa: E402


def test_rank_biserial_sign():
    assert rank_biserial([5, 6, 7], [1, 2, 3]) == 1.0
    assert rank_biserial([1, 2, 3], [5, 6, 7]) == -1.0
    assert rank_biserial([1, 2], [1, 2]) == 0.0


def test_group_tests_reproduce_the_documented_results():
    df = clean_data(pd.read_csv(ROOT / "data/raw/Dengue_Raw_Research_Data_v1.csv"))
    t = compare_groups(df, n_boot=100).set_index("variable")
    assert len(t) == 19 and int((t["p_holm"] < 0.05).sum()) == 16          # 16 of 19 hold after Holm
    assert (t["p_holm"] >= t["p"]).all() and (t["p_holm"] <= 1).all()
    assert abs(t.loc["Appetite loss", "difference"] - 69.31) < 0.01        # Phase I: +69.31 pp
    assert t.loc["Rash", "p_holm"] > 0.05
    odds = adjusted_exposure_odds(df)
    assert abs(odds.loc["C(household_dengue_exposure_14d, Treatment('No'))[T.Yes]", "odds_ratio"] - 1.73) < 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
