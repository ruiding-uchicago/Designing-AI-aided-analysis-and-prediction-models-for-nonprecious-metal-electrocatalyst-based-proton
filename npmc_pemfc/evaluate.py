"""Metrics and grid search with k-fold cross-validation."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV


def _pearson(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan


def regression_metrics(y_true, y_pred, band: float | None = None) -> dict:
    """R2, RMSE, MAE, Pearson r and, with `band`, the share of predictions within +/- band."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    out = {"n": len(y_true), "r2": r2_score(y_true, y_pred),
           "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
           "mae": mean_absolute_error(y_true, y_pred), "r": _pearson(y_true, y_pred)}
    if band is not None:
        out[f"within_{band:g}"] = float(np.mean(np.abs(y_pred - y_true) <= band))
    return {k: round(float(v), 4) if k != "n" else v for k, v in out.items()}


def curve_rows(Y, P) -> list[dict]:
    """Per-curve metrics over the observed (non-NaN) grid points of each row."""
    Y, P = np.asarray(Y, float), np.asarray(P, float)
    rows = []
    for y, p in zip(Y, P):
        m = np.isfinite(y)
        ok = m.sum() >= 2 and np.ptp(y[m]) > 0
        rows.append({"points": int(m.sum()),
                     "r2": round(float(r2_score(y[m], p[m])), 4) if ok else np.nan,
                     "rmse_V": round(float(np.sqrt(np.mean((y[m] - p[m]) ** 2))), 4),
                     "r": round(_pearson(y[m], p[m]), 4) if ok else np.nan})
    return rows


def curve_metrics(Y, P) -> dict:
    """Mean per-curve R2 / r, and RMSE pooled over all observed points (V)."""
    Y, P = np.asarray(Y, float), np.asarray(P, float)
    rows = curve_rows(Y, P)
    m = np.isfinite(Y)
    return {"curves": len(Y), "mean_curve_r2": round(float(np.nanmean([r["r2"] for r in rows])), 4),
            "mean_curve_r": round(float(np.nanmean([r["r"] for r in rows])), 4),
            "rmse_V": round(float(np.sqrt(np.mean((Y[m] - P[m]) ** 2))), 4)}


def _curve_r2(est, X, Y):
    return curve_metrics(Y, est.predict(X))["mean_curve_r2"]


def _curve_neg_mse(est, X, Y):
    Y, P = np.asarray(Y, float), est.predict(X)
    m = np.isfinite(Y)
    return -float(np.mean((Y[m] - P[m]) ** 2))


SCORING = {"reg": {"r2": "r2", "mse": "neg_mean_squared_error"},
           "curve": {"r2": _curve_r2, "mse": _curve_neg_mse},
           "clf": {"accuracy": "accuracy", "f1": "f1"}}


def search(pipe, grid: dict, X, y, folds: list, kind: str = "reg", n_jobs=None) -> tuple:
    """Grid search over the given CV folds. Returns (best refitted estimator, CV summary).

    Selection: mean CV R2 (regression, curves) or accuracy (classification).
    """
    scoring = SCORING[kind]
    refit = "accuracy" if kind == "clf" else "r2"
    gs = GridSearchCV(pipe, grid or {}, scoring=scoring, refit=refit, cv=folds, n_jobs=n_jobs,
                      error_score=np.nan)
    gs.fit(X, y)
    res, i = gs.cv_results_, gs.best_index_
    per_fold = {k: np.array([res[f"split{f}_test_{k}"][i] for f in range(len(folds))]) for k in scoring}
    if "mse" in per_fold:
        per_fold["rmse"] = np.sqrt(-per_fold.pop("mse"))
    cv = {"folds": len(folds), "candidates": len(res["params"])}
    for k, v in per_fold.items():
        cv[f"{k}_mean"], cv[f"{k}_std"] = round(float(np.nanmean(v)), 4), round(float(np.nanstd(v)), 4)
    cv["best_params"] = {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
    return gs.best_estimator_, cv
