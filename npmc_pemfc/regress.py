"""Maximum power density (MPD) regression: 15 algorithms and an ANN.

benchmark()  : each model is scored by k-fold CV on the training part, refitted on it, and its
               test metrics are reported. profile "quick" / "paper": the published setting
               (config.REG_TUNED); "full": grid search over config.REG_GRIDS.
ann_map()    : CV R2 / RMSE of the ANN over hidden layers x neurons per layer.
"""
from __future__ import annotations

import warnings

import pandas as pd
from sklearn.model_selection import ParameterGrid

from . import config as C
from .data import cv_folds, features, holdout, load, target
from .evaluate import regression_metrics, search
from .models import param_grid, regressor


def grid_for(name: str, profile: str) -> dict:
    if profile in ("quick", "paper"):
        return {k: [v] for k, v in C.REG_TUNED[name].items()}
    if profile == "full":
        return C.REG_GRIDS[name]
    raise ValueError(f"profile must be 'quick', 'paper' or 'full', got {profile!r}")


def benchmark(models=None, profile: str = "quick", test_size: float = C.TEST_SIZE, groups: str | None = C.GROUPS,
              df=None) -> tuple:
    """Returns (table, fitted models, test predictions).

    table: one row per fitted model with CV mean/std (R2, RMSE) and test R2, RMSE, MAE, r and the
    share of predictions within +/- config.WITHIN_BAND, sorted by CV R2. table.attrs["skipped"]
    lists models whose optional dependency is missing. df: any table with the same columns.
    """
    df = load() if df is None else df
    X, y = features(df), target(df, "mpd").to_numpy()
    tr, te = holdout(df, test_size, groups)
    folds = cv_folds(df.iloc[tr], C.CV_FOLDS, groups)
    rows, fitted, skipped = [], {}, []
    preds = pd.DataFrame({"row": te, "mpd_true": y[te]})
    if "sample" in df:
        preds.insert(1, "sample", df["sample"].iloc[te].to_numpy())
    for name in list(models or C.REGRESSORS):
        grid = grid_for(name, profile)
        try:
            pipe = regressor(name)
        except ImportError as e:
            warnings.warn(f"skipping {name}: {e}")
            skipped.append(name)
            continue
        est, cv = search(pipe, param_grid(name, grid), X.iloc[tr], y[tr], folds, "reg",
                         n_jobs=None if name == "ANN" else C.N_JOBS)
        p = est.predict(X.iloc[te])
        fitted[name], preds[name] = est, p
        test = regression_metrics(y[te], p, band=C.WITHIN_BAND)
        rows.append({"model": name, "cv_r2_mean": cv["r2_mean"], "cv_r2_std": cv["r2_std"],
                     "cv_rmse_mean": cv["rmse_mean"], "cv_rmse_std": cv["rmse_std"],
                     **{f"test_{k}": v for k, v in test.items() if k != "n"}, "best_params": cv["best_params"]})
    if not rows:
        raise RuntimeError(f"no model could be fitted (skipped: {skipped})")
    table = pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False, ignore_index=True)
    table.attrs.update(profile=profile, groups=groups, train=len(tr), test=len(te), skipped=skipped)
    return table, fitted, preds


def ann_map(profile: str = "quick", test_size: float = C.TEST_SIZE, groups: str | None = C.GROUPS,
            df=None) -> pd.DataFrame:
    """CV metrics of the ANN for each (n_layers, n_neurons) of the map.

    profile "quick": config.ANN_ARCH_GRID["quick"]; "paper" / "full": the 7 x 8 map of the study,
    ANN_ARCH_GRID["paper"] (also the ANN grid of benchmark(profile="full")).
    """
    arch_grid = C.ANN_ARCH_GRID["quick" if profile == "quick" else "paper"]
    df = load() if df is None else df
    X, y = features(df), target(df, "mpd").to_numpy()
    tr, _ = holdout(df, test_size, groups)
    folds = cv_folds(df.iloc[tr], C.CV_FOLDS, groups)
    rows = []
    for arch in ParameterGrid(arch_grid):
        grid = {**{k: [v] for k, v in C.ANN_TUNED.items()}, **{k: [v] for k, v in arch.items()}}
        _, cv = search(regressor("ANN"), param_grid("ANN", grid), X.iloc[tr], y[tr], folds, "reg")
        rows.append({**arch, **{k: cv[k] for k in ("r2_mean", "r2_std", "rmse_mean", "rmse_std")}})
    return pd.DataFrame(rows).sort_values("r2_mean", ascending=False, ignore_index=True)


def best_by_cv(table: pd.DataFrame) -> str:
    """Model with the highest mean CV R2."""
    return str(table.loc[table["cv_r2_mean"].idxmax(), "model"])
