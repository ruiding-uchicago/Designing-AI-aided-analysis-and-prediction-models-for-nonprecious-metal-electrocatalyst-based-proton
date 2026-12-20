"""Command line: python -m npmc_pemfc [--data PATH] <command> [options]   (one JSON or one CSV on stdout)

  info                                                    data overview (JSON)
  classify --model dt|xgb --profile --groups --out --plot  high-MPD classifier, rules / feature ranking (JSON)
  regress  --models --profile --groups --preds --out      MPD benchmark, 15 algorithms + ANN (JSON)
  ann-map  --profile --groups                             ANN CV map over hidden layers x neurons (CSV)
  curves   --profile --groups --test-rows --preds --out   polarization-curve ANN (JSON)
  predict  --model --input                                apply a saved model to new conditions (CSV)

--data PATH      a CSV with the same column names as data/npmc_pemfc.csv (default: that table).
--profile        quick | paper | full for classify and regress (quick and paper: published settings;
                 full: grid search over the study's search space); quick | paper for ann-map and curves.
--groups COLUMN  rows sharing a value of COLUMN stay in the same partition.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings


def _split_args(p, profiles=("quick", "paper", "full")):
    from .config import GROUPS, TEST_SIZE
    p.add_argument("--profile", default="quick", choices=list(profiles))
    p.add_argument("--test-size", type=float, default=TEST_SIZE, help="fraction of rows for the test metrics")
    p.add_argument("--groups", default=GROUPS, metavar="COLUMN",
                   help="rows sharing a value of this column stay in the same partition")


def _save(path, **obj):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _dump(obj):
    print(json.dumps(obj, indent=1, default=str))


def main(argv=None):
    p = argparse.ArgumentParser(prog="npmc_pemfc", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", metavar="PATH", help="CSV with the same column names (default: data/npmc_pemfc.csv)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")

    c = sub.add_parser("classify")
    c.add_argument("--model", default="dt", choices=["dt", "xgb"])
    _split_args(c)
    c.add_argument("--out", help="save the fitted classifier (pickle)")
    c.add_argument("--plot", help="decision tree figure (png/pdf; needs matplotlib)")

    r = sub.add_parser("regress")
    r.add_argument("--models", nargs="*", help="default: all of config.REGRESSORS")
    _split_args(r)
    r.add_argument("--preds", help="CSV of test predictions per model")
    r.add_argument("--out", help="save the model with the best mean CV R2 (pickle)")

    m = sub.add_parser("ann-map")
    _split_args(m, ("quick", "paper"))

    v = sub.add_parser("curves")
    _split_args(v, ("quick", "paper"))
    v.add_argument("--test-rows", type=int, nargs="*", help="0-based table rows for the test metrics")
    v.add_argument("--preds", help="CSV of measured vs predicted test curves")
    v.add_argument("--out", help="save the fitted curve model (pickle)")

    q = sub.add_parser("predict")
    q.add_argument("--model", required=True, help="pickle written by classify / regress / curves --out")
    q.add_argument("--input", required=True, help="CSV with the feature columns (missing ones take the training medians)")
    a = p.parse_args(argv)

    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    from . import data
    df = data.load(a.data) if a.data else None

    if a.cmd == "info":
        _dump(data.summary(df))
    elif a.cmd == "classify":
        from .classify import fit, plot_tree
        pipe, rep = fit(a.model, a.profile, test_size=a.test_size, groups=a.groups, df=df)
        if a.out:
            _save(a.out, task="high_mpd", model=pipe)
            rep["saved"] = a.out
        if a.plot and a.model == "dt":
            try:
                plot_tree(pipe, a.plot)
                rep["plot"] = a.plot
            except ImportError as e:
                warnings.warn(f"skipping the tree figure: {e}")
                rep["skipped"] = ["plot"]
        _dump(rep)
    elif a.cmd == "regress":
        from .regress import benchmark, best_by_cv
        table, fitted, preds = benchmark(a.models, a.profile, test_size=a.test_size, groups=a.groups, df=df)
        if a.preds:
            preds.to_csv(a.preds, index=False)
        out = {**table.attrs, "results": table.to_dict("records")}
        if a.out:
            best = best_by_cv(table)
            _save(a.out, task="mpd", name=best, model=fitted[best])
            out["saved"] = {"path": a.out, "model": best}
        _dump(out)
    elif a.cmd == "ann-map":
        from .regress import ann_map
        ann_map(a.profile, test_size=a.test_size, groups=a.groups, df=df).to_csv(sys.stdout, index=False)
    elif a.cmd == "curves":
        from .curves import fit
        pipe, rep, long = fit(a.profile, test_size=a.test_size, test_idx=a.test_rows, groups=a.groups, df=df)
        if a.preds:
            long.to_csv(a.preds, index=False)
        if a.out:
            _save(a.out, task="curve", model=pipe)
            rep["saved"] = a.out
        _dump(rep)
    elif a.cmd == "predict":
        import numpy as np
        import pandas as pd
        with open(a.model, "rb") as f:
            obj = pickle.load(f)
        new = data.load(a.input)
        X = data.features(new)
        model = obj["model"]
        if obj["task"] == "curve":
            from .curves import predict
            out = predict(model, new)
        elif obj["task"] == "high_mpd":
            out = pd.DataFrame({"high_mpd_pred": model.predict(X),
                                "p_high": np.clip(model.predict_proba(X)[:, 1], 0, 1).round(4)})
        else:
            out = pd.DataFrame({"mpd_pred_mW_cm2": model.predict(X).round(2)})
        if "sample" in new and obj["task"] != "curve":
            out.insert(0, "sample", new["sample"].to_numpy())
        out.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
