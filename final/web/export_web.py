"""Export everything the static web app needs from the notebook outputs.

Run from the final/ folder after the notebook:  python web/export_web.py
Writes  web/js/models.js  (fitted models as plain numbers; inference lives in web/js/infer.js)
        web/js/data.js    (metadata, survey rows, result tables)
        web/assets/*.svg  (the animated illustrations, taken from app/app.py)
        web/check.json    (sklearn probabilities for every row, used by web/check_infer.js)
"""
import ast, json, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT))
from src.dengue_pipeline import FEATURES, NUMERIC_FEATURES, BINARY_FEATURES, NOMINAL_FEATURES  # noqa: E402

r6 = lambda a: np.asarray(a, dtype=float).tolist()   # full precision: tree thresholds can sit within 1e-8 of an input


def prep_params(prep):
    num = prep.named_transformers_["num"]
    cat = prep.named_transformers_["cat"]
    return {"num": NUMERIC_FEATURES, "bin": BINARY_FEATURES, "cat": NOMINAL_FEATURES,
            "median": r6(num.named_steps["impute"].statistics_), "mean": r6(num.named_steps["scale"].mean_),
            "scale": r6(num.named_steps["scale"].scale_), "levels": [list(map(str, c)) for c in cat.categories_]}


def tree(t):
    v = t.value[:, 0, :]
    p1 = (v[:, 1] / v.sum(axis=1)).tolist()
    return {"l": t.children_left.tolist(), "r": t.children_right.tolist(), "f": t.feature.tolist(),
            "t": t.threshold.tolist(), "p": [round(x, 8) for x in p1]}


def model_params(m):
    name = type(m).__name__
    if name == "LogisticRegression":
        return {"type": "lr", "coef": r6(m.coef_[0]), "b": float(m.intercept_[0])}
    if name == "SVC":
        return {"type": "svc", "sv": np.round(m.support_vectors_, 8).tolist(), "dual": r6(m.dual_coef_[0]), "b": float(m.intercept_[0]),
                "gamma": float(m._gamma), "A": float(m.probA_[0]), "B": float(m.probB_[0])}
    if name == "DecisionTreeClassifier":
        return {"type": "dt", "trees": [tree(m.tree_)]}
    if name == "RandomForestClassifier":
        return {"type": "rf", "trees": [tree(e.tree_) for e in m.estimators_]}
    raise ValueError(name)


# ---- models -------------------------------------------------------------------
all_models = joblib.load(ROOT / "models" / "all_models.joblib")
meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())
models = {}
for n, pipe in all_models.items():
    assert list(pipe.named_steps) == ["prep", "model"], f"{n}: only the preprocessed pipeline is exported, got {list(pipe.named_steps)}"
    models[n] = {"prep": prep_params(pipe.named_steps["prep"]), **model_params(pipe.named_steps["model"])}

X = pd.read_csv(ROOT / "data" / "processed" / "dengue_model_ready.csv")
Xf = X[FEATURES].copy()
Xf["temp_f"] = Xf["temp_f"].where(Xf["temp_f"].between(*meta["temp_window"]))
check = {n: p.predict_proba(Xf)[:, 1].round(10).tolist() for n, p in all_models.items()}
(WEB / "check.json").write_text(json.dumps({"rows": json.loads(X[FEATURES].to_json(orient="records")), "proba": check}))
(WEB / "js" / "models.js").write_text("window.MODELS=" + json.dumps(models, separators=(",", ":")) + ";")

# ---- data -----------------------------------------------------------------------
T = lambda n: pd.read_csv(ROOT / "outputs" / "tables" / f"{n}.csv", index_col=0)
imp = T("step_e_permutation_importance")
data = {
    "meta": meta,
    "cols": FEATURES + ["dengue_positive"],
    "rows": json.loads(X[FEATURES + ["dengue_positive"]].to_json(orient="values")),
    "cvD": json.loads(T("app_cv_step_D").reset_index().to_json(orient="records")),
    "test": json.loads(T("app_test").reset_index().to_json(orient="records")),
    "importance": {k: float(v) for k, v in imp["AUC drop"].items()} if "AUC drop" in imp else {},
}
(WEB / "js" / "data.js").write_text("window.DATA=" + json.dumps(data, separators=(",", ":")) + ";")

# ---- svg illustrations: reuse the functions in app/app.py without importing streamlit ---------------------
src = (ROOT / "app" / "app.py").read_text(encoding="utf-8")
tree_ = ast.parse(src)
want = {"PAL", "RBC_DEFS", "MOSQ_CSS", "mosquito_group", "hero_svg", "chase_svg", "icon_svg"}
keep = [n for n in tree_.body if (isinstance(n, ast.FunctionDef) and n.name in want)
        or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in want)]
ns = {"np": np}
exec(compile(ast.Module(keep, []), "app_svgs", "exec"), ns)
(WEB / "assets" / "hero.svg").write_text(ns["hero_svg"](), encoding="utf-8")
(WEB / "assets" / "chase.svg").write_text(ns["chase_svg"](), encoding="utf-8")
for k in ("drop", "ecg", "cells", "mosquito"):
    (WEB / "assets" / f"icon-{k}.svg").write_text(ns["icon_svg"](k), encoding="utf-8")
print("exported", list(models), "| best:", meta["best_model"])
