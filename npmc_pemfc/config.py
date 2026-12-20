"""All settings in one place.

Sections: data | evaluation | classification (decision tree, XGBoost) |
maximum-power-density regression (15 algorithms + ANN) | polarization-curve ANN | models per stage.

Profiles (CLI --profile, Python profile=):
  quick  interactive use. Classification and MPD regression run the published settings
         (CLF_TUNED, REG_TUNED; all fit in seconds); the curve ANN runs CURVE_QUICK;
         the ANN architecture map runs ANN_ARCH_GRID["quick"].
  paper  the hyper-parameters selected in the study (SI Table S2): CLF_TUNED, REG_TUNED, ANN_TUNED,
         CURVE_TUNED, and the 7 x 8 architecture map ANN_ARCH_GRID["paper"].
  full   grid search over the search space used in the study: CLF_GRIDS, REG_GRIDS.
"""

# ---------------------------------------------------------------- data
TABLE_FILE = "npmc_pemfc.csv"                  # data/, 140 rows x 176 columns
CATALYST = [  # NPMC properties (13)
    "bet_m2_g", "micropore_frac", "mesopore_frac", "macropore_frac",
    "fe_wt_frac", "co_wt_frac", "n_at_frac", "o_at_frac", "s_at_frac",
    "n_pyridinic_frac", "n_pyrrolic_frac", "n_graphitic_frac", "n_oxidized_frac",
]
MEA = [  # MEA fabrication and fuel-cell operating conditions (13)
    "membrane_um", "ionomer_catalyst_ratio", "cathode_loading_mg_cm2", "anode_pt_mg_cm2",
    "anode_pt_wt_frac", "hotpress_T_C", "hotpress_time_min", "hotpress_P_MPa",
    "humidity_pct", "cell_T_C", "h2_flow_ml_min", "o2_flow_ml_min", "back_pressure_MPa",
]
FEATURES = CATALYST + MEA                      # 26 model inputs (SI Table S1)
MPD = "mpd_mW_cm2"                             # maximum power density (mW cm-2)
CURRENTS = [0] + list(range(100, 2900, 100))   # mA cm-2 grid of the polarization curve
CURVE = ["ocv_V"] + [f"V_{j}" for j in CURRENTS[1:]]  # 29 cell voltages (V)
HIGH_MPD = 700                                 # class "high" = MPD >= 700 mW cm-2
CLASS_NAMES = ["low", "high"]

# ---------------------------------------------------------------- evaluation
TEST_SIZE = 0.15         # fraction of rows for the test metrics
GROUPS = None            # optional column name; rows sharing a value stay in the same partition
CV_FOLDS = 5             # k-fold CV of the grid searches (5 in the study)
WITHIN_BAND = 70         # mW cm-2; share of MPD predictions within +/- this band (10 % of HIGH_MPD)
N_JOBS = -1              # parallel workers for the scikit-learn grid searches
XGB_N_JOBS = 1           # threads per XGBoost model (the grid search runs models in parallel)
IMPUTE_STRATEGY = "median"   # missing inputs, filled inside every model pipeline
TORCH_THREADS_DARWIN = 1     # PyTorch intra-op threads on macOS

# ---------------------------------------------------------------- classification (MPD >= HIGH_MPD)
# Published settings (SI Table S2). The tree is a CART with gini impurity (SI Figure S1).
CLF_TUNED = {
    "dt": {"criterion": "gini", "max_depth": 9},
    "xgb": {"objective": "reg:squarederror", "learning_rate": 0.1, "n_estimators": 2000, "max_depth": 5,
            "reg_lambda": 0.1, "reg_alpha": 0.1, "subsample": 0.6},
}
# Search space of the study (5-fold GridSearchCV, accuracy).
CLF_GRIDS = {
    "dt": {"criterion": ["gini"], "max_depth": [8, 9, 10]},
    "xgb": {"objective": ["reg:squarederror"], "max_depth": [5, 7, 9, 11], "learning_rate": [0.01, 0.05, 0.1],
            "n_estimators": [1000, 2000], "subsample": [0.6, 0.7, 0.8, 0.9],
            "reg_lambda": [0.1], "reg_alpha": [0.1]},
}
IMPORTANCE_TYPE = "weight"   # XGBoost "F score" = number of splits on a feature ("gain" also reported)
RULES_DECIMALS = 3           # thresholds printed in the decision-tree rules
TREE_PLOT = {"figsize": (28, 14), "dpi": 150, "fontsize": 7}

# ---------------------------------------------------------------- MPD regression
REGRESSORS = ["LR", "Ridge", "BayesianRidge", "KernelRidge", "SGD", "GPR", "KNN", "SVR",
              "DT", "ExtraTree", "RF", "Bagging", "AdaBoost", "GB", "XGB", "ANN"]

# MPD network (SI Table S2; Figure 1): 4 hidden layers x 50 neurons, chosen from the layer x neuron
# map (SI Figures S5-S6); 200 epochs, read from the train/validation loss curves (Figure 4a).
ANN_TUNED = {"n_layers": 4, "n_neurons": 50, "activation": "relu", "dropout": 0.0, "l2": 1e-4,
             "lr": 0.002, "batch_size": 40, "epochs": 200, "val_fraction": 0.1}
ADAM_BETAS = (0.9, 0.999)    # Adam beta1, beta2 of both networks (SI Table S2)

# Published settings of the 15 scikit-learn / XGBoost regressors (SI Table S2).
REG_TUNED = {
    "LR": {},
    "Ridge": {"alpha": 8, "solver": "saga"},
    "BayesianRidge": {"max_iter": 50},
    "KernelRidge": {"alpha": 1, "kernel": "rbf", "gamma": 0.1, "degree": 2, "coef0": 0.01},
    "SGD": {"loss": "epsilon_insensitive", "penalty": "elasticnet", "fit_intercept": False,
            "max_iter": 2000, "epsilon": 1, "learning_rate": "invscaling"},
    "GPR": {},
    "KNN": {"n_neighbors": 9, "weights": "distance", "algorithm": "brute", "leaf_size": 2, "p": 1},
    "SVR": {"kernel": "rbf", "max_iter": 100, "degree": 2, "gamma": "scale", "epsilon": 0.01, "coef0": 100},
    "DT": {"criterion": "absolute_error", "max_depth": 13, "splitter": "random",
           "min_samples_split": 7, "max_features": 1.0},
    "ExtraTree": {"criterion": "squared_error", "splitter": "random", "max_depth": 14,
                  "min_samples_split": 8, "min_samples_leaf": 4},
    "RF": {"n_estimators": 200, "max_depth": 15, "min_samples_split": 4, "min_samples_leaf": 2,
           "max_features": "log2"},
    "Bagging": {"n_estimators": 100, "max_samples": 50, "max_features": 25},
    "AdaBoost": {"n_estimators": 700, "learning_rate": 1, "loss": "square"},
    "GB": {"n_estimators": 400, "max_depth": 5, "min_samples_split": 2, "max_features": "log2",
           "loss": "huber", "learning_rate": 0.1, "subsample": 0.6},           # friedman_mse splits
    "XGB": {"objective": "reg:squarederror", "learning_rate": 0.01, "n_estimators": 400, "max_depth": 5,
            "subsample": 0.5, "reg_lambda": 0.1, "reg_alpha": 0.1},
    "ANN": ANN_TUNED,
}

# Search space of the study (5-fold GridSearchCV).
REG_GRIDS = {
    "LR": {},
    "Ridge": {"alpha": [0.1, 0.2, 0.4, 0.8, 1, 1.6, 2, 4, 8], "solver": ["saga", "auto"]},
    "BayesianRidge": {"max_iter": [50, 100, 200, 400, 800]},
    "KernelRidge": {"alpha": [1, 1.5, 2], "kernel": ["rbf", "linear"], "gamma": [0.1, 0.5, 1, 2],
                    "degree": [2, 3, 4], "coef0": [0.01, 0.1, 0.5, 1, 10, 50, 100, 200, 500, 1000]},
    "SGD": {"loss": ["squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"],
            "penalty": ["l2", "elasticnet"], "fit_intercept": [True, False], "max_iter": [500, 1000, 2000],
            "epsilon": [0.001, 0.01, 0.1, 1], "learning_rate": ["invscaling", "constant", "optimal", "adaptive"]},
    "GPR": {},
    "KNN": {"n_neighbors": list(range(1, 10)), "weights": ["uniform", "distance"],
            "algorithm": ["auto", "ball_tree", "kd_tree", "brute"], "leaf_size": [2, 10, 20, 30, 40, 50, 100],
            "p": list(range(1, 10))},
    "SVR": {"kernel": ["rbf", "linear", "poly"],
            "max_iter": [100, 200, 300, 400, 500, 600, 700, 800, 1000, 1100, 1200, 1300, 1400, 1500],
            "degree": [2, 3, 4], "gamma": ["scale", "auto"], "epsilon": [0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 1],
            "coef0": [100, 200, 300, 400, 500, 600, 700, 800, 1000, 1100, 1200, 1300, 1400, 1500]},
    "DT": {"criterion": ["squared_error", "absolute_error"], "max_depth": list(range(5, 15)),
           "splitter": ["random", "best"], "min_samples_split": list(range(2, 10)),
           "max_features": [1.0, "sqrt", "log2"]},
    "ExtraTree": {"criterion": ["squared_error", "absolute_error"], "splitter": ["best", "random"],
                  "max_depth": list(range(5, 15)), "min_samples_split": [2, 4, 6, 8],
                  "min_samples_leaf": [1, 2, 4, 8]},
    "RF": {"n_estimators": [200, 400, 800], "max_depth": [5, 10, 15], "min_samples_split": [2, 4, 6, 8],
           "min_samples_leaf": [2, 4, 8], "max_features": [1.0, "sqrt", "log2"]},
    "Bagging": {"n_estimators": [10, 50, 100, 200, 400], "max_samples": [5, 10, 50], "max_features": [5, 10, 25]},
    "AdaBoost": {"n_estimators": [300, 500, 700, 1000], "learning_rate": [0.01, 0.1, 1, 2], "loss": ["square"]},
    "GB": {"n_estimators": [200, 400, 800], "max_depth": [5, 10, 15],
           "min_samples_split": [2, 4, 6, 8], "max_features": [1.0, "sqrt", "log2"],
           "loss": ["squared_error", "absolute_error", "huber", "quantile"],
           "learning_rate": [0.01, 0.1, 0.2], "subsample": [0.6, 0.8, 1]},
    "XGB": {"objective": ["reg:squarederror"], "learning_rate": [0.01, 0.1, 1],
            "n_estimators": [100, 200, 400, 1000, 2000, 4000, 8000], "max_depth": [5, 7, 9, 11],
            "subsample": [0.5, 0.6, 0.7, 0.8, 0.9], "reg_lambda": [0.1], "reg_alpha": [0.1]},
}

# ANN architecture map: hidden layers x neurons per layer, scored by k-fold CV, other settings at
# ANN_TUNED. "paper" is the 7 x 8 = 56 map of the study (SI Figures S5-S7).
ANN_ARCH_GRID = {
    "quick": {"n_layers": [2, 4], "n_neurons": [25, 50]},
    "paper": {"n_layers": [1, 2, 3, 4, 5, 6, 7], "n_neurons": [5, 10, 20, 30, 40, 50, 60, 70]},
}
REG_GRIDS["ANN"] = {**{k: [v] for k, v in ANN_TUNED.items()}, **ANN_ARCH_GRID["paper"]}

# Search space of the other MPD-network settings in the study (kept for reference; not used by `full`).
ANN_SEARCH = {
    "n_neurons": list(range(50, 750, 25)),
    "activation": ["relu", "tanh", "sigmoid", "softsign", "hard_sigmoid", "softplus"],
    "l2": [1e-4, 5e-4, 8e-4, 1e-3, 2e-3, 5e-3, 1e-2, 5e-2, 0.1],
    "dropout": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "epochs": [200, 400, 600, 800],
    "batch_size": list(range(20, 200, 20)),
    "lr": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
}

# ---------------------------------------------------------------- polarization-curve ANN (29 outputs)
# Published curve network (SI Table S2): 4 hidden layers x 1800 neurons, dropout 0.8, 1250 epochs,
# training monitored on the loss curves (SI Figure S8). Profile "paper".
CURVE_TUNED = {"n_layers": 4, "n_neurons": 1800, "activation": "relu", "dropout": 0.8, "l2": 1e-4,
               "lr": 0.001, "batch_size": 120, "epochs": 1250, "val_fraction": 0.15}
# Fast setting for interactive use (4 x 256, seconds on a laptop CPU). Profile "quick".
CURVE_QUICK = {**CURVE_TUNED, "n_neurons": 256, "dropout": 0.2, "batch_size": 40, "epochs": 300}

# Search space of the curve-network settings in the study (kept for reference).
CURVE_SEARCH = {
    "n_neurons": list(range(100, 2000, 100)),
    "activation": ["relu", "tanh", "sigmoid", "softsign", "hard_sigmoid"],
    "l2": [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1],
    "dropout": [0.0, 0.2, 0.4, 0.6, 0.8],
    "epochs": [250, 500, 750, 1000, 1250, 1500, 1750],
    "batch_size": list(range(20, 200, 20)),
    "lr": [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1],
}

# ---------------------------------------------------------------- models per stage of the study
STAGES = {
    "design_rules": {"task": "high_mpd", "model": "dt", "setting": "CLF_TUNED['dt']",
                     "result": "tree rules (Figure 2, SI Figure S1)"},
    "feature_ranking": {"task": "high_mpd", "model": "xgb", "setting": "CLF_TUNED['xgb']",
                        "result": "F-score ranking of the 26 inputs (Figure 3)"},
    "mpd_benchmark": {"task": "mpd", "models": REGRESSORS, "setting": "REG_TUNED",
                      "result": "16-algorithm comparison (Figure 4c, SI Figures S2-S4)"},
    "mpd_prediction": {"task": "mpd", "model": "ANN", "setting": "ANN_TUNED",
                       "result": "MPD of new catalyst/MEA conditions (Figure 4b)"},
    "curve_prediction": {"task": "curve", "model": "ANN", "setting": "CURVE_TUNED",
                         "result": "29-point I-V and power curves (Figure 5)"},
}
