# Polarization-curve ANN

Code: `curves.py`, `ann.py`. Settings: `config.CURVE_TUNED`, `CURVE_QUICK`, `CURVE_SEARCH`, `CURVE`, `CURRENTS`.

The MPD network is extended to the whole I–V curve: the output layer has 29 neurons, one per grid point (open-circuit voltage and 100–2800 mA cm⁻² in 100 mA cm⁻² steps). Power density follows as P = j · V on the grid.

## Settings

| profile | setting | hidden layers × neurons | dropout | L2 | Adam lr | batch | epochs |
|---|---|---|---|---|---|---|---|
| `paper` | `CURVE_TUNED`, the published curve network (SI Table S2) | 4 × 1800 | 0.8 | 1e-4 | 0.001 | 120 | 1250 |
| `quick` | `CURVE_QUICK`, fast setting for interactive use | 4 × 256 | 0.2 | 1e-4 | 0.001 | 40 | 300 |

ReLU activations, Adam β = 0.9/0.999. 15 % of the training rows record the train/validation loss curves (`pipe[-1].history_`, last values in `report["final_loss"]`). `CURVE_SEARCH` records the search space of the curve-network settings in the study (neurons 100–1900, five activations, L2, dropout 0–0.8, epochs 250–1750, batch 20–180, learning rate 1e-5–0.1).

## Procedure (`curves.fit(profile, groups=None, df=None)`, CLI `curves`)

1. Inputs: median imputer → standard scaler. Each of the 29 voltages is standardized.
2. Loss: MSE on the standardized voltages plus the L2 penalty.
3. 5-fold CV gives `report["cv"]`; the refitted network predicts the test curves.

## Metrics

Per test curve, over its reported grid points (`report["per_curve"]`):
- `r2`: R² of predicted vs. measured voltage.
- `r`: Pearson correlation of predicted and measured voltage.
- `rmse_V`: RMSE in volts.

`report["test"]` gives the mean per-curve R² and r and the RMSE pooled over all test points. `--preds curves.csv` writes a long table (`current_mA_cm2`, `V_meas`, `V_pred`, `P_meas_mW_cm2`, `P_pred_mW_cm2`) for plotting.

## Predicting new MEAs

```bash
python -m npmc_pemfc curves --profile paper --out curve.pkl
python -m npmc_pemfc predict --model curve.pkl --input data/npmc_pemfc.csv   # V and P on the 29-point grid per input row
```

`--input` takes any CSV with the feature columns (`config.FEATURES`). The predicted MPD of a design is the maximum of `P_pred_mW_cm2` over the grid (100 mA cm⁻² resolution). The ranges spanned by the table are given by `data.features(data.load()).describe()`.

## Practical use

- `quick`: about 10 s for CV and refit on a laptop CPU.
- `paper`: 6 fits (5 CV folds + refit) of the 4 × 1800 network, about 3 min on a laptop CPU; a CUDA GPU is used when PyTorch finds one.

## Takeaways used downstream

- One network with a 29-neuron output predicts whole I–V and power-density curves of MEAs with different catalysts, conditions and performance levels (Figure 5; Refs. 44, 45, 46 and 5b of the paper).
- Predictions follow the measured curves most closely in the high-voltage (low-current) region, the region that matters for practical operation.
- The wider output needs a much wider network than the MPD model: 4 × 1800 with strong dropout (0.8) and 1250 epochs, with the loss curves monitored for overfitting (SI Figure S8).
- Typical use: screen candidate MEA designs by predicted curve and MPD before building them, then add the measured curves to the table.
