# Maximum power density regression: 15 algorithms and an ANN

Code: `regress.py`, `models.py`, `ann.py`, `evaluate.py`. Settings: `config.REGRESSORS`, `REG_TUNED`, `REG_GRIDS`, `ANN_TUNED`, `ANN_ARCH_GRID`, `ANN_SEARCH`, `ADAM_BETAS`.

## Models

| family | `config.REGRESSORS` |
|---|---|
| linear | `LR`, `Ridge`, `BayesianRidge`, `SGD` |
| kernel / distance | `KernelRidge`, `GPR`, `KNN`, `SVR` |
| single tree | `DT`, `ExtraTree` |
| ensembles | `RF`, `Bagging`, `AdaBoost`, `GB`, `XGB` |
| neural network | `ANN` (PyTorch, `[ann]` extra) |

Every model is a pipeline: median imputer → standard scaler → model, with the target standardized as well (`TransformedTargetRegressor`; the ANN standardizes its target internally).

## Benchmark (`regress.benchmark(models, profile, groups=None, df=None)`, CLI `regress`)

1. Each model is scored by 5-fold CV and refitted.
   - `profile="quick"` / `"paper"`: `REG_TUNED`, the published setting of each model (SI Table S2), one setting per model (CV still gives mean ± std).
   - `profile="full"`: grid search over `REG_GRIDS`, the search space of the study (SVR 24,696 settings, KNN 4,536, GB 3,888, DT 960, ANN 56, …), selected by mean CV R².
2. Metrics per model: CV R² and RMSE (mean ± std), test R², RMSE, MAE, Pearson r (`test_r`) and the share of predictions within ±70 mW cm⁻² (10 % of the 700 mW cm⁻² bar).
3. The table is sorted by CV R². `--out` saves the model with the best mean CV R². `--preds` writes the test predictions of every model.
4. A model whose optional dependency is missing (the ANN without PyTorch) is skipped with a warning and listed under `skipped`.

## ANN

`ANN_TUNED` (SI Table S2, Figure 1): 4 hidden layers × 50 neurons, ReLU, dropout 0, L2 = 1e-4 on the weights, Adam (lr 0.002, β = 0.9/0.999), batch 40, 200 epochs.

- 10 % of the training rows record train/validation loss per epoch (`pipe[-1].history_`). The epoch count is read from this curve: the study stopped at epoch 200, where the validation loss turns upward (Figure 4a).
- `ann-map` (or `regress.ann_map`) scores hidden layers × neurons per layer by 5-fold CV. `profile="paper"` is the 7 × 8 = 56 map of the study (`ANN_ARCH_GRID["paper"]`: 1–7 layers × 5–70 neurons, SI Figures S5–S6); `"quick"` is 2 × 2. It returns mean ± std of R² and RMSE per architecture. `regress --profile full` searches the same 56 architectures.
- `ANN_SEARCH` records the search space of the other network settings in the study (neurons, activation, L2, dropout, epochs, batch size, learning rate).

## Practical use

- Published settings: about 20 s on a laptop for all 16 models. Full grids: SVR, KNN and GB dominate (tens of minutes with all cores); the ANN map takes 56 × 5 fits.
- Predicting new MEAs: `regress --models ANN --out mpd.pkl`, then `predict --model mpd.pkl --input data/npmc_pemfc.csv` (or any CSV with the feature columns). Missing feature columns are filled with the training medians.

## Takeaways used downstream

- Ranking of the algorithm families in the study (Figures 4c, S2–S4): linear models are the weakest; KNN and SVR improve on them; the single decision tree is better suited to classification; ensembles do better on average, with gradient boosting the strongest of the 15 scikit-learn/XGBoost models; the ANN is the most accurate and is the model used for MPD and polarization-curve prediction (`config.STAGES`).
- Architecture: 4 hidden layers × 50 neurons is the optimum of the 7 × 8 layer × neuron map (Figures S5–S6).
- Training length: 200 epochs, where the validation loss starts to rise (Figure 4a).
- Training time differs little across the 56 architectures on GPU hardware (Figure S7), so the study chose the network by accuracy rather than size.
