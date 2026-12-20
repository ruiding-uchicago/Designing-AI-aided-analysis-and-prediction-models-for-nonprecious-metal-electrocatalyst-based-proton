"""Polarization-curve ANN: 26 inputs -> 29 cell voltages (OCV and 100-2800 mA cm-2).

The ANN is the MPD network with a 29-neuron output layer. profile "paper": the published
4 x 1800 network (config.CURVE_TUNED); "quick": 4 x 256 (config.CURVE_QUICK).
Missing voltages are masked in the loss and the metrics. Power density is j * V on the grid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import cv_folds, features, holdout, load, target
from .evaluate import curve_metrics, curve_rows, search
from .models import param_grid, regressor

SETTINGS = {"quick": C.CURVE_QUICK, "paper": C.CURVE_TUNED}


def fit(profile: str = "quick", test_size: float = C.TEST_SIZE, test_idx=None, groups: str | None = C.GROUPS,
        df=None) -> tuple:
    """Returns (fitted pipeline, report, long table of measured vs predicted test curves).

    test_idx: optional positional test rows. df: any table with the columns of data/npmc_pemfc.csv.
    """
    if profile not in SETTINGS:
        raise ValueError(f"profile must be 'quick' or 'paper', got {profile!r}")
    pipe = regressor("ANN")
    df = load() if df is None else df
    X, Y = features(df), target(df, "curve").to_numpy()
    tr, te = holdout(df, test_size, groups, test_idx=test_idx)
    folds = cv_folds(df.iloc[tr], C.CV_FOLDS, groups)
    grid = {k: [v] for k, v in SETTINGS[profile].items()}
    pipe, cv = search(pipe, param_grid("ANN", grid), X.iloc[tr], Y[tr], folds, "curve")
    P = pipe.predict(X.iloc[te])
    per = pd.DataFrame(curve_rows(Y[te], P))
    if "sample" in df:
        per.insert(0, "sample", df["sample"].iloc[te].to_numpy())
    per.insert(0, "row", te)
    hist = pipe[-1].history_
    report = {"profile": profile, "groups": groups, "train": len(tr), "cv": cv,
              "test": curve_metrics(Y[te], P), "per_curve": per.to_dict("records"),
              "final_loss": {k: round(v[-1], 4) for k, v in hist.items() if v}}
    return pipe, report, long_table(df.iloc[te], P, Y[te])


def predict(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """Predicted voltage (V) and power density (mW cm-2) on the current grid, one block per input row."""
    P = pipe.predict(X.reindex(columns=C.FEATURES).astype(float))
    return long_table(X, P)


def long_table(df: pd.DataFrame, P, Y=None) -> pd.DataFrame:
    j = np.asarray(C.CURRENTS, float)
    out = []
    for k in range(len(P)):
        part = {"input": k, "current_mA_cm2": j, "V_pred": P[k], "P_pred_mW_cm2": j * P[k]}
        if "sample" in df:
            part["sample"] = df["sample"].iloc[k]
        if Y is not None:
            part["V_meas"], part["P_meas_mW_cm2"] = Y[k], j * Y[k]
        out.append(pd.DataFrame(part))
    return pd.concat(out, ignore_index=True)
