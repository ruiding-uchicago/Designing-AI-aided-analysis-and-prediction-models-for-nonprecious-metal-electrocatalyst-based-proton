"""Model pipelines.

regressor(name)  : median imputer -> standard scaler -> model, target standardized
                   (TransformedTargetRegressor); the ANN standardizes its targets itself.
classifier(name) : median imputer -> model.
param_grid()     : prefixes a config grid with the pipeline step names.

A model whose optional dependency is missing raises ImportError when it is built.
"""
from __future__ import annotations

from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


def _imputer():
    return SimpleImputer(strategy=C.IMPUTE_STRATEGY, keep_empty_features=True)


def _base_regressor(name: str):
    from sklearn import ensemble, gaussian_process, kernel_ridge, linear_model, neighbors, svm, tree
    if name == "XGB":
        from xgboost import XGBRegressor
        return XGBRegressor(n_jobs=C.XGB_N_JOBS)
    return {
        "LR": linear_model.LinearRegression, "Ridge": linear_model.Ridge,
        "BayesianRidge": linear_model.BayesianRidge, "KernelRidge": kernel_ridge.KernelRidge,
        "SGD": linear_model.SGDRegressor, "GPR": gaussian_process.GaussianProcessRegressor,
        "KNN": neighbors.KNeighborsRegressor, "SVR": svm.SVR, "DT": tree.DecisionTreeRegressor,
        "ExtraTree": tree.ExtraTreeRegressor, "RF": ensemble.RandomForestRegressor,
        "Bagging": ensemble.BaggingRegressor, "AdaBoost": ensemble.AdaBoostRegressor,
        "GB": ensemble.GradientBoostingRegressor,
    }[name]()


def _prefix(name: str) -> str:
    return "model__" if name == "ANN" else "model__regressor__"


def regressor(name: str, params: dict | None = None) -> Pipeline:
    if name == "ANN":
        from .ann import TorchMLPRegressor, require_torch
        require_torch()
        model = TorchMLPRegressor()
    else:
        model = TransformedTargetRegressor(regressor=_base_regressor(name), transformer=StandardScaler())
    pipe = Pipeline([("impute", _imputer()), ("scale", StandardScaler()), ("model", model)])
    return pipe.set_params(**{_prefix(name) + k: v for k, v in (params or {}).items()})


def classifier(name: str, params: dict | None = None) -> Pipeline:
    if name == "dt":
        from sklearn.tree import DecisionTreeClassifier
        model = DecisionTreeClassifier()
    elif name == "xgb":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_jobs=C.XGB_N_JOBS)
    else:
        raise ValueError(f"unknown classifier {name!r}")
    pipe = Pipeline([("impute", _imputer()), ("model", model)])
    return pipe.set_params(**{"model__" + k: v for k, v in (params or {}).items()})


def param_grid(name: str, grid: dict, kind: str = "reg") -> dict:
    pre = _prefix(name) if kind == "reg" else "model__"
    return {pre + k: list(v) for k, v in grid.items()}
