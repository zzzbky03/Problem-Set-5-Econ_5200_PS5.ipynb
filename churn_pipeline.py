"""Churn model pipeline (ECON 5200 PS5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = ["tenure_months", "monthly_fee", "logins_30d", "support_tickets_90d", "days_since_login"]
CAT_COLS = ["segment", "plan"]


def build_pipeline(num_cols: list[str] = NUM_COLS, cat_cols: list[str] = CAT_COLS,
                   model=None) -> Pipeline:
    """Return the pipeline, with every preprocessing step fitted inside the CV folds."""
    if model is None:
        model = LogisticRegression(C=10.0, max_iter=1000)
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)])
    return Pipeline([("prep", prep), ("model", model)])


def calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    """Return the expected calibration error over equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.digitize(y_prob, edges[1:-1])
    total = 0.0
    for b in range(bins):
        in_bin = which == b
        if in_bin.sum() > 0:
            total += in_bin.mean() * abs(y_prob[in_bin].mean() - y_true[in_bin].mean())
    return float(total)


def evaluate(model: Pipeline, X: pd.DataFrame, y) -> dict:
    """Return the metric set, calibration included."""
    y = np.asarray(y)
    p = model.predict_proba(X)[:, 1]
    assert len(p) == len(y), "X and y must have the same number of rows"
    order = np.argsort(-p, kind="stable")
    k = round(0.1 * len(y))
    return {"base_rate": float(y.mean()),
            "average_precision": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "calibration_error": calibration_error(y, p),
            "mean_predicted": float(p.mean()),
            "top_decile_lift": float(y[order[:k]].mean() / y.mean())}


def targeting_value(model: Pipeline, X: pd.DataFrame, y, cost: float, depth: float, save_rate: float,
                    value_col: str = "monthly_fee", months: int = 12) -> float:
    """Return the expected retained revenue from targeting the top `depth` share."""
    assert 0 < depth <= 1, "depth is a share of customers, between 0 and 1"
    assert 0 <= save_rate <= 1, "save_rate is a share, between 0 and 1"
    y = np.asarray(y)
    p = model.predict_proba(X)[:, 1]
    order = np.argsort(-p, kind="stable")
    top = order[:round(depth * len(y))]
    value = months * X[value_col].to_numpy()
    return float(save_rate * (value[top] * y[top]).sum() - cost * len(top))


def check_no_leak(model: Pipeline, X_train: pd.DataFrame) -> None:
    """Fail if the preprocessing learned anything from rows outside X_train."""
    fresh = clone(model[:-1]).fit(X_train)
    assert np.allclose(fresh.transform(X_train), model[:-1].transform(X_train)), \
        "preprocessing leaked: it was fitted on rows outside X_train"


def _demo_data(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return small simulated data so the module can run on its own."""
    r = np.random.default_rng(seed)
    segment = r.choice(["new", "price_sensitive", "loyal"], size=n, p=[0.3, 0.4, 0.3])
    X = pd.DataFrame({"segment": segment,
                      "plan": np.where(r.random(n) < 0.3, "annual", "monthly"),
                      "tenure_months": r.integers(1, 73, n),
                      "monthly_fee": np.round(r.uniform(15, 60, n), 2),
                      "logins_30d": r.poisson(8, n),
                      "support_tickets_90d": r.poisson(0.7, n),
                      "days_since_login": r.exponential(7, n)})
    log_odds = (-1.3 + np.where(segment == "new", 1.0, np.where(segment == "loyal", -1.0, 0.0))
                + 0.35 * X["support_tickets_90d"] - 0.06 * X["logins_30d"] + 0.04 * X["days_since_login"])
    y = (r.random(n) < 1 / (1 + np.exp(-log_odds))).astype(int)
    X.loc[r.random(n) < 0.1, "days_since_login"] = np.nan
    return X, y


if __name__ == "__main__":
    X_tr, y_tr = _demo_data(6000, 1)
    X_new, y_new = _demo_data(3000, 2)
    model = build_pipeline().fit(X_tr, y_tr)
    check_no_leak(model, X_tr)
    print("leak check passed on the clean model")
    results = evaluate(model, X_new, y_new)
    for name in results:
        print(name, round(results[name], 4))
    for d in [0.1, 0.2, 0.3]:
        value = targeting_value(model, X_new, y_new, cost=30, depth=d, save_rate=0.3)
        print("depth", d, "expected retained revenue:", round(value, 0))
    leaky = build_pipeline().fit(pd.concat([X_tr, X_new]), np.r_[y_tr, y_new])
    try:
        check_no_leak(leaky, X_tr)
        raise SystemExit("the leak check should have failed on a model fitted on every row")
    except AssertionError as err:
        print("leak check failed on the leaky model, as it should:", err)
