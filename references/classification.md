# High-MPD classification: decision tree and XGBoost

Code: `classify.py`. Settings: `config.HIGH_MPD`, `CLF_TUNED`, `CLF_GRIDS`, `IMPORTANCE_TYPE`, `STAGES`.

Question: which catalyst properties and MEA conditions separate cells with MPD ≥ 700 mW cm⁻² from the rest?

## Procedure (`classify.fit(model, profile, groups=None, df=None)`, CLI `classify`)

1. Label `high_mpd` = MPD ≥ 700 mW cm⁻².
2. Pipeline: median imputer → classifier.
3. Settings, scored by 5-fold CV:
   - `profile="quick"` / `"paper"`: the published setting `CLF_TUNED` (SI Table S2).
     - dt: CART, gini, max depth 9.
     - xgb: 2000 trees, depth 5, learning rate 0.1, subsample 0.6, L1 = L2 = 0.1, objective `reg:squarederror`.
   - `profile="full"`: grid search over `CLF_GRIDS`, the search space of the study (dt: depth 8–10; xgb: 96 settings), selected by mean CV accuracy.
4. Report (`report["cv"]`, `report["test"]`): accuracy and F1, confusion matrix (rows = true low/high, columns = predicted low/high), precision and recall per class, F1 of the high class, support-weighted precision.

## Interpretation

- **Decision tree (`dt`)**: `report["rules"]` is the tree as text (`sklearn.tree.export_text`). Thresholds are in the units of `references/data.md`; each leaf shows the training counts `[low, high]`. Nodes near the root cover many samples and give the general design rules. `--plot tree.png` draws the tree (needs matplotlib).
- **XGBoost (`xgb`)**: `report["importance"]` ranks the 26 inputs by F score (number of splits that use the feature, `IMPORTANCE_TYPE = "weight"`) and also lists total gain. Each entry is tagged `catalyst` or `MEA/operation`, so the two levels can be compared.
- The study reads design rules from the tree and ranks feature importance with XGBoost, the ensemble that generalizes better (SI material 3).

## Practical use

- Both models fit in seconds with the published setting; the full XGBoost grid (96 settings × 5 folds, 1000–2000 trees) takes minutes.
- `--out clf.pkl`, then `predict --model clf.pkl --input data/npmc_pemfc.csv` returns the class and P(high) per row of any table with the feature columns.

## Takeaways used downstream

**Decision tree (Figure 2, SI Figure S1)**
- Root: N content first. The shortest path to high MPD is N atomic fraction > 0.082 and humidity > 80 % (9 high-MPD training samples).
- Humidity is a senior node: humidified feed gas.
- BET surface area is the parent node of the rest of the tree, with the threshold 907.25 m² g⁻¹: a larger area exposes more active sites.
- Cathode loading ≤ 4.1 mg cm⁻² (4th layer, the most general of the four loading nodes). 2–4 mg cm⁻² is the common window (76 % of the records); thicker cathodes add mass and ohmic transport losses.
- Ionomer/catalyst mass ratio < 0.57.
- Lower nodes: mesopore share, Fe content and back pressure. Back pressure > 0.203 MPa covers more than three times the samples of > 0.15 MPa; MPD rises with back pressure.
- Below 907.25 m² g⁻¹ BET area, S doping is favoured.
- Thinner membranes: Nafion 211/212 (25/50 µm, 86 % of the records).
- Pyridinic + metal–N share > 37.5 % of total N (M–Nx sites).
- The Pt weight fraction of the anode Pt/C appears as a factor, a parameter rarely considered in NPMC studies.

**XGBoost ranking (Figure 3)**
- Top three by F score: back pressure, cathode loading, BET surface area.
- Operating temperature ranks ninth.
- Six of the top ten features are operating conditions, with generally higher F scores than catalyst properties. N-species composition ranks low.

**Consequences**
- MEA fabrication and operating conditions weigh as much as intrinsic catalyst properties, so NPMCs are best judged in fuel-cell (MEA) tests, not only in half-cell tests.
- Design window for a high-MPD NPMC MEA: N-rich catalyst with large BET area (> ~900 m² g⁻¹) and > 37.5 % pyridinic/metal–N, humidified gas, 2–4.1 mg cm⁻² cathode loading, ionomer/catalyst < 0.57, thin Nafion membrane, back pressure > ~0.2 MPa.
