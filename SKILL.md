---
name: npmc-pemfc
description: ML workflow for proton-exchange membrane fuel cells (PEMFCs) with nonprecious-metal catalyst (NPMC) cathodes. It ships a 140-record literature database (176 columns: synthesis, catalyst structure and composition, half-cell results, MEA fabrication and operation, maximum power density, 29-point polarization curves) and the published models on its 26 inputs - decision-tree and XGBoost classification of high-power conditions, a 16-algorithm power-density regression benchmark, and ANN prediction of power density and full I–V curves. Use it to query the database, extract design heuristics, rank features, train or compare models with the published or re-tuned hyper-parameters, or predict power density and polarization curves for new catalyst/MEA conditions.
license: MIT
---

# NPMC-PEMFC: agent-ready AI models for nonprecious-metal-catalyst fuel cells

This repository is self-contained and is the preferred starting point: the data table and the code for every stage are here.

Read this file first. Open a `references/` page only when the task needs it.

## What is here

- `data/npmc_pemfc.csv`: 140 single-cell tests from 63 papers, 176 columns (~90 KB).
  - Synthesis: precursors and amounts, pyrolysis atmosphere/temperature/time, heating rate, acid wash.
  - Catalyst: BET area, pore shares, Raman I_D/I_G, metal (Fe, Co, Pt, Zn, Mn, Cu) and XPS (N, O, S, N species) content.
  - Half-cell: onset and half-wave potentials, cycling durability.
  - MEA and operation: membrane, ionomer ratio, loadings, active area, spraying, hot pressing, humidity, temperature, flows, back pressure.
  - Results: maximum power density (MPD), current density at 0.6/0.8 V, cell voltages at open circuit and 100–2800 mA cm⁻².
  - 26 of the columns (13 catalyst, 13 MEA/operation) are the model inputs.
- `npmc_pemfc/`: the method as a small package. Every setting is in `npmc_pemfc/config.py`: feature lists, the 700 mW cm⁻² bar, the published hyper-parameters of every model (SI Table S2), the search spaces of the study, the ANN architectures and the model used at each stage (`config.STAGES`).

## Setup

```bash
pip install -e .            # core: numpy, pandas, scikit-learn, xgboost
pip install -e '.[ann]'     # + PyTorch for the ANN (MPD and polarization curves)
pip install -e '.[plot]'    # + matplotlib for the decision-tree figure
```

## Fast paths (CLI prints one JSON or one CSV)

```bash
python -m npmc_pemfc info                                                     # rows, papers, missing values, target ranges
python -m npmc_pemfc classify --model dt --plot tree.png --out clf.pkl        # high-MPD decision tree: rules + confusion matrix
python -m npmc_pemfc classify --model xgb                                     # XGBoost classifier: feature ranking (F score, gain)
python -m npmc_pemfc regress --preds mpd_preds.csv --out mpd.pkl              # 15 algorithms + ANN; saves the best-CV model
python -m npmc_pemfc ann-map                                                  # ANN CV map over hidden layers x neurons (CSV)
python -m npmc_pemfc curves --preds curves.csv --out curve.pkl                # polarization-curve ANN, 4 x 256 (quick)
python -m npmc_pemfc curves --profile paper --out curve_paper.pkl             # published 4 x 1800 curve network
python -m npmc_pemfc predict --model curve.pkl --input data/npmc_pemfc.csv    # V and P = jV per input row (CSV)
python -m npmc_pemfc predict --model mpd.pkl --input data/npmc_pemfc.csv      # MPD per input row (CSV)
python -m npmc_pemfc predict --model clf.pkl --input data/npmc_pemfc.csv      # high-MPD class and P(high) per row (CSV)
python -m npmc_pemfc --data data/npmc_pemfc.csv regress --models RF XGB       # any CSV with the same column names
```

`--profile` (default `quick`):
- `classify`, `regress`: `quick` and `paper` run the published hyper-parameters (`CLF_TUNED`, `REG_TUNED`; seconds). `full` grid-searches the search space of the study (`CLF_GRIDS`, `REG_GRIDS`; the SVR, KNN and GB grids take tens of minutes).
- `curves`: `quick` is a 4 × 256 network (`CURVE_QUICK`, seconds). `paper` is the published 4 × 1800 network with dropout 0.8 and 1250 epochs (`CURVE_TUNED`; about 3 min on a laptop CPU).
- `ann-map`: `quick` scores 2 × 2 architectures; `paper` scores the 7 × 8 layer × neuron map of the study.

`--groups COLUMN` keeps rows that share a value of COLUMN (for example `title`) in the same partition. `--data PATH`, given before the command, runs it on another CSV with the same column names.

## Python entry points

```python
from npmc_pemfc import data, classify, regress, curves, models, config
df = data.load(); X = data.features(df); y = data.target(df, "mpd")    # "high_mpd" | "mpd" | "curve"
pipe, rep = classify.fit("dt"); print(rep["rules"])                    # tree rules, CV and test metrics
pipe, rep = classify.fit("xgb", profile="paper"); rep["importance"]    # published XGBoost setting, F-score ranking
table, fitted, preds = regress.benchmark(["RF", "GB", "ANN"])          # CV mean/std + test metrics per model
pipe, rep, long = curves.fit(profile="quick")                          # 4 x 256 curve network
pipe, rep, long = curves.fit(profile="paper")                          # published 4 x 1800 curve network
curves.predict(pipe, df.head(3))                                       # voltage and power on the 0-2800 mA cm-2 grid
models.regressor("ANN", config.ANN_TUNED).fit(X, y)                    # any model as an sklearn pipeline
config.STAGES, config.REG_TUNED["SVR"], config.REG_GRIDS["SVR"]        # model per stage, published setting, search space
```

Own table with the same column names → `data.load(path)` → pass `df=` to `classify.fit` / `regress.benchmark` / `curves.fit`.

## Where to look

| task | read |
|---|---|
| all 176 columns, units, model inputs, targets | `references/data.md` |
| decision tree / XGBoost classification; takeaways: design rules and feature ranking of the study | `references/classification.md` |
| MPD regression benchmark, 16 models, ANN settings and architecture map; takeaways: algorithm ranking, chosen network | `references/mpd_regression.md` |
| polarization-curve ANN, predicting new MEAs; takeaways: curve-network setting and where predictions are strongest | `references/polarization_curves.md` |

## Invariants

- Model inputs are the 26 columns of `config.FEATURES`, in the units of `references/data.md`.
- "High" MPD means MPD ≥ 700 mW cm⁻² (`config.HIGH_MPD`), the US DOE-referenced level for NPMC MEAs.
- Curves live on the 0, 100, …, 2800 mA cm⁻² grid; 0 V = the cell cannot deliver that current.
- Power density is P = j · V; the MPD of a predicted curve is the maximum of P over the grid.
