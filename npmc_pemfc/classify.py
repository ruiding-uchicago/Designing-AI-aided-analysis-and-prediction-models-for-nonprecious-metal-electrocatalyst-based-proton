"""Which conditions lead to a high maximum power density (MPD >= config.HIGH_MPD)?

dt  : CART decision tree (gini); its rules are the readable design heuristics.
xgb : XGBoost classifier; its split counts ("F score") rank the 26 features.

profile "quick" / "paper": the published setting (config.CLF_TUNED), still scored by k-fold CV.
profile "full": grid search over config.CLF_GRIDS. The report gives CV and test metrics.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from . import config as C
from .data import cv_folds, features, holdout, load, target
from .evaluate import search
from .models import classifier, param_grid


def grid_for(model: str, profile: str) -> dict:
    if profile in ("quick", "paper"):
        return {k: [v] for k, v in C.CLF_TUNED[model].items()}
    if profile == "full":
        return C.CLF_GRIDS[model]
    raise ValueError(f"profile must be 'quick', 'paper' or 'full', got {profile!r}")


def test_report(y_true, y_pred) -> dict:
    """Confusion matrix (rows = true low/high, columns = predicted low/high) and class metrics."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {"n": int(len(y_true)), "confusion_true_x_pred": cm.tolist(),
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": {"low": round(p[0], 4), "high": round(p[1], 4)},
            "recall": {"low": round(r[0], 4), "high": round(r[1], 4)},
            "f1_high": round(f[1], 4),
            "weighted_precision": round(float(np.average(p, weights=s)) if s.sum() else 0.0, 4)}


def rules(pipe) -> str:
    """Decision-tree rules as text (thresholds in the table's units)."""
    from sklearn.tree import export_text
    return export_text(pipe[-1], feature_names=C.FEATURES, class_names=C.CLASS_NAMES, show_weights=True,
                       decimals=C.RULES_DECIMALS)


def importance(pipe) -> list[dict]:
    """XGBoost feature ranking: split count ("F score", config.IMPORTANCE_TYPE) and total gain."""
    booster = pipe[-1].get_booster()
    out = {}
    for kind in ("weight", "gain"):
        sc = booster.get_score(importance_type=kind)
        for i, name in enumerate(C.FEATURES):
            out.setdefault(name, {"feature": name, "group": "catalyst" if name in C.CATALYST else "MEA/operation"})
            out[name][kind] = round(float(sc.get(f"f{i}", 0.0)), 3)
    return sorted(out.values(), key=lambda d: -d[C.IMPORTANCE_TYPE])


def fit(model: str = "dt", profile: str = "quick", test_size: float = C.TEST_SIZE, groups: str | None = C.GROUPS,
        df=None) -> tuple:
    """Returns (fitted pipeline, report dict). df: any table with the columns of data/npmc_pemfc.csv."""
    df = load() if df is None else df
    X, y = features(df), target(df, "high_mpd").to_numpy()
    tr, te = holdout(df, test_size, groups, stratify=y)
    folds = cv_folds(df.iloc[tr], C.CV_FOLDS, groups, stratify=y[tr])
    pipe, cv = search(classifier(model), param_grid(model, grid_for(model, profile), "clf"), X.iloc[tr], y[tr],
                      folds, "clf", n_jobs=C.N_JOBS)
    report = {"model": model, "profile": profile, "groups": groups, "threshold_mW_cm2": C.HIGH_MPD,
              "train": {"n": len(tr), "high": int(y[tr].sum())}, "cv": cv,
              "test": test_report(y[te], pipe.predict(X.iloc[te]))}
    if model == "dt":
        report["depth"], report["leaves"] = int(pipe[-1].get_depth()), int(pipe[-1].get_n_leaves())
        report["rules"] = rules(pipe)
    else:
        report["importance"] = importance(pipe)
    return pipe, report


def plot_tree(pipe, path: str):
    """Draw the fitted decision tree (needs matplotlib, the [plot] extra)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn import tree
    fig = plt.figure(figsize=C.TREE_PLOT["figsize"])
    tree.plot_tree(pipe[-1], feature_names=C.FEATURES, class_names=C.CLASS_NAMES, filled=True,
                   rounded=True, fontsize=C.TREE_PLOT["fontsize"])
    fig.savefig(path, dpi=C.TREE_PLOT["dpi"], bbox_inches="tight")
    plt.close(fig)
