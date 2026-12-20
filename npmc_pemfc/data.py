"""Load the PEMFC table and build features, targets and train/test/CV splits.

data/npmc_pemfc.csv: 140 single-cell H2/O2 PEMFC records with NPMC cathodes from 63 papers,
176 columns. Column meanings and units: references/data.md.

load(path) reads any CSV with the same columns. Headers in the long form of the study's
database (RENAME keys) are mapped to the column names on load.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold,
                                     StratifiedKFold, train_test_split)

from . import config as C

_PKG = Path(__file__).resolve().parent
DATA_DIR = _PKG / "data" if (_PKG / "data").is_dir() else _PKG.parent / "data"  # installed | source tree
TABLE = DATA_DIR / C.TABLE_FILE

RENAME = {  # long-form header of the study's database (whitespace-stripped) -> column name
    # provenance
    'Title': 'title', 'Year': 'year', 'Sample Name': 'sample',
    'Paper Type(1 for material papers 0 for fuel cell papers)': 'paper_type',
    # metal content
    'Pt Content wt/%': 'pt_wt_frac', 'Zn Content wt/%': 'zn_wt_frac', 'Mn Cotent wt/%': 'mn_wt_frac',
    'Cu Cotent wt/%': 'cu_wt_frac', 'Co Cotent wt/%': 'co_wt_frac',
    'Fe Cotent wt/%(ICP for metal)': 'fe_wt_frac', 'Fe': 'fe_wt_pct',
    # XPS composition
    'N Content at/%': 'n_at_frac', 'O Content at/%': 'o_at_frac', 'S Content at/%': 's_at_frac',
    'Pyridinic N+metal N Content at/%': 'n_pyridinic_at_frac', 'Pyrrolic N Content at/%': 'n_pyrrolic_at_frac',
    'Graphitic N Content at/%': 'n_graphitic_at_frac', 'Oxidized N Content at/%': 'n_oxidized_at_frac',
    'sum': 'n_species_sum_at_frac', 'Pyridinic N+metal N Content ratio at/%': 'n_pyridinic_frac',
    'Pyrrolic N Content ratio at/%': 'n_pyrrolic_frac', 'Graphitic N Content ratio at/%': 'n_graphitic_frac',
    'Oxidized N Content ratio at/%': 'n_oxidized_frac',
    # precursors (amount as reported, mostly mg)
    'Precursor Type(mg)': 'precursors', 'FeC2O4·2H2O': 'prec_fec2o4_2h2o_mg', 'Fe(acac)3': 'prec_fe_acac3_mg',
    'Fe(NO3)3': 'prec_fe_no3_3_mg', 'Fe(NO3)3.9H2O': 'prec_fe_no3_3_9h2o_mg', 'FeCl2': 'prec_fecl2_mg',
    'FeCl3': 'prec_fecl3_mg', 'Fe(SCN)3': 'prec_fe_scn_3_mg', 'FeSO4.7H2O': 'prec_feso4_7h2o_mg',
    'Fe(Ac)2': 'prec_fe_ac_2_mg', 'Ferrocene': 'prec_ferrocene_mg',
    'Ferrocene(diffusion)': 'prec_ferrocene_vapor_mg',
    'Tris-1,10phenanthroline iron(II) perchlorate': 'prec_fe_phen3_clo4_2_mg', 'Fe powder': 'prec_fe_powder_mg',
    'FePc': 'prec_fepc_mg', 'PFeTTPP': 'prec_pfettpp_mg', 'FeTMPPCl': 'prec_fetmppcl_mg',
    'Fe–corrole': 'prec_fe_corrole_mg', 'Fe(acac)3.1': 'prec_fe_acac3_2_mg', 'hemin': 'prec_hemin_mg',
    'ZnO': 'prec_zno_mg', 'CoTMPP': 'prec_cotmpp_mg', 'Co(NO3)2.6H2O': 'prec_co_no3_2_6h2o_mg',
    'Co(Ac)2': 'prec_co_ac_2_mg', 'CoCl2': 'prec_cocl2_mg', 'VB12': 'prec_vitamin_b12_mg',
    'Mn(Ac)2': 'prec_mn_ac_2_mg', 'H2PtCl6': 'prec_h2ptcl6_mg', 'TMPP': 'prec_tmpp_mg',
    'Zinc nitrate hexahydrate': 'prec_zn_no3_2_6h2o_mg', 'ZnCl2': 'prec_zncl2_mg',
    'imidazole': 'prec_imidazole_mg', '2-methylimidazole': 'prec_2_methylimidazole_mg',
    'H3BTT.2HCl': 'prec_h3btt_2hcl_mg', 'purchased ZIF-8': 'prec_zif8_commercial_mg',
    'furfuryl alcohol': 'prec_furfuryl_alcohol_mg', 'mPDA': 'prec_mpda_mg', 'nicarbazin': 'prec_nicarbazin_mg',
    'EDA(ethylenediamine )': 'prec_ethylenediamine_mg',
    'ammonium peroxidisulfate': 'prec_ammonium_persulfate_mg', 'PANI(by aniline)': 'prec_pani_aniline_mg',
    'PAN powder': 'prec_pan_powder_mg', 'triethylenetetramine': 'prec_triethylenetetramine_mg',
    'polyimide': 'prec_polyimide_mg', 'poly(methyl methacrylate)': 'prec_pmma_mg',
    'Pyrrole(monomer)': 'prec_pyrrole_mg',
    'polyacrylonitrile-polymethacrylic acid copolymer': 'prec_pan_pmaa_copolymer_mg', 'MWCNT': 'prec_mwcnt_mg',
    'CNF': 'prec_cnf_mg', 'PSS coated GO': 'prec_pss_go_mg', 'GO': 'prec_go_mg',
    'Graphene nano-platelets (GNP)': 'prec_gnp_mg', 'PEI': 'prec_pei_mg', 'C3N4': 'prec_c3n4_mg',
    'melamine': 'prec_melamine_mg', 'cyanamide': 'prec_cyanamide_mg', 'dicyandiamide': 'prec_dicyandiamide_mg',
    '1,10-phenanthroline': 'prec_phenanthroline_mg', 'Vulcan XC-72R': 'prec_vulcan_xc72r_mg',
    'acid-treated KJ600': 'prec_kj600_acid_treated_mg', 'KJ600': 'prec_kj600_mg', 'BP2000': 'prec_bp2000_mg',
    'EC300': 'prec_ec300_mg', 'ZnO.1': 'prec_zno_2_mg', 'SBA-15': 'prec_sba15_mg', 'MMT': 'prec_mmt_mg',
    'SiO2': 'prec_sio2_mg', 'NaCl': 'prec_nacl_mg', 'OMS': 'prec_oms_mg', 'PTFE': 'prec_ptfe_mg',
    'Fe3O4 microspheres': 'prec_fe3o4_microspheres_mg', 'ZIF-NC': 'prec_zif_nc_mg', 'CTAB': 'prec_ctab_mg',
    'F127': 'prec_f127_mg', 'PVP': 'prec_pvp_mg', 'NaOH': 'prec_naoh_mg',
    'Tetraethyl orthosilicate': 'prec_teos_mg', 'PmPDA-KJ600': 'prec_pmpda_kj600_mg',
    # heat treatment and acid wash
    'First Pyrolysis Temperature in amonia /℃': 'pyro1_nh3_T_C',
    'First Pyrolysis Time amonia/h': 'pyro1_nh3_time_h',
    'First Pyrolysis Temperature in inert atomosphere/℃': 'pyro1_inert_T_C',
    'First Pyrolysis Time inert/h': 'pyro1_inert_time_h',
    'First Pyrolysis Temperature in H2 atomosphere/℃': 'pyro1_h2_T_C',
    'First Pyrolysis Time H2/h': 'pyro1_h2_time_h', 'Rising Rate ℃/min': 'ramp_C_min',
    'Acid Wash (1 for yes 0 for no)': 'acid_wash', 'Acid concentration (M)': 'acid_conc_M',
    'Acid wash temperature/℃': 'acid_wash_T_C', 'Acid wash time/h': 'acid_wash_time_h',
    'Second Pyrolysis temperature inert/℃': 'pyro2_inert_T_C',
    'Second Pyrolysis time inert': 'pyro2_inert_time_h',
    'Second Pyrolysis temperature amonia/℃': 'pyro2_nh3_T_C',
    'Second Pyrolysis time amonia/h': 'pyro2_nh3_time_h', 'Second Pyrolysis temperature H2/℃': 'pyro2_h2_T_C',
    'Second Pyrolysis time H2/h': 'pyro2_h2_time_h',
    # structure
    'Raman ID/IG ratio': 'raman_id_ig', 'BET Surface Area cm2/g': 'bet_m2_g',
    'Micropore ratio': 'micropore_frac', 'Mesopore ratio': 'mesopore_frac', 'Macropore ratio': 'macropore_frac',
    # half-cell tests
    'Onset Potential in Acid Condition (vs. RHE)': 'onset_V_rhe',
    'Half Wave Potential in Acid Condition (vs. RHE)': 'half_wave_V_rhe',
    'Durability in O2 mV/10000Cycle': 'durability_o2_mV_10k',
    'Durability in N2 mV/10000Cycle': 'durability_n2_mV_10k',
    # MEA and operation
    'I/C Ratio(ionomer/catalyst)': 'ionomer_catalyst_ratio', 'Effective Area cm2': 'active_area_cm2',
    'Cathodic Loading Amount mg cm-2': 'cathode_loading_mg_cm2',
    'Anodic Platinum Loading Amount mgPt cm-2': 'anode_pt_mg_cm2',
    'Anodic catalyst type x wt% Pt/C': 'anode_pt_wt_frac', 'Membrane': 'membrane',
    'Membrane Thickness': 'membrane_um', 'Hot Press Temperature ℃': 'hotpress_T_C',
    'Hot Press Time min': 'hotpress_time_min', 'Hot Press Pressure Mpa': 'hotpress_P_MPa',
    'Humidity %': 'humidity_pct', 'Spray(1 for yes 0 for no)': 'spray', 'Operating Temperature ℃': 'cell_T_C',
    'Flowing rate of H2 ml min-1': 'h2_flow_ml_min', 'Flowing rate of O2 ml min-1': 'o2_flow_ml_min',
    'Back Pressure Mpa': 'back_pressure_MPa',
    # performance
    'Maximum Power Density mW cm-2': 'mpd_mW_cm2', 'higher than 700': 'mpd_ge_700',
    'Current density at 0.6V mA/cm2': 'j_0p6V_mA_cm2', 'Current density at 0.8V mA/cm2': 'j_0p8V_mA_cm2',
    'Open Circuit Voltage V': 'ocv_V',
    # cell voltage at 100-2800 mA cm-2
    **{f"Voltage {j}mA cm0": f"V_{j}" for j in range(100, 2900, 100)},
}

COLUMNS = list(RENAME.values())   # the 176 columns of data/npmc_pemfc.csv, in order


def load(path: str | Path | None = None, encoding: str = "utf-8") -> pd.DataFrame:
    """The table, one row per polarization test. Empty cells are NaN."""
    df = pd.read_csv(path or TABLE, keep_default_na=False, na_values=[""], encoding=encoding)
    df.columns = [RENAME.get(str(c).strip(), str(c).strip()) for c in df.columns]
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    """The 26 model inputs (config.FEATURES); NaN where not reported."""
    return df.reindex(columns=C.FEATURES).astype(float)


def target(df: pd.DataFrame, task: str):
    """'mpd' -> MPD (mW cm-2); 'high_mpd' -> 1 if MPD >= HIGH_MPD else 0; 'curve' -> 29 voltages (V)."""
    if task == "mpd":
        return df[C.MPD].astype(float)
    if task == "high_mpd":
        return (df[C.MPD] >= C.HIGH_MPD).astype(int)
    if task == "curve":
        return df[C.CURVE].astype(float)
    raise ValueError(f"unknown task {task!r}")


def group_labels(df: pd.DataFrame, groups: str) -> np.ndarray:
    """Values of the column `groups`, one label per row."""
    if groups not in df.columns:
        raise KeyError(f"column {groups!r} not in the table")
    return df[groups].astype(str).to_numpy()


def holdout(df: pd.DataFrame, test_size: float = C.TEST_SIZE, groups: str | None = C.GROUPS,
            stratify=None, test_idx=None):
    """(train_idx, test_idx) positional indices.

    groups=None: train_test_split (stratified when `stratify` labels are given).
    groups=COLUMN: GroupShuffleSplit, or one fold of StratifiedGroupKFold when `stratify` is given.
    test_idx: explicit test rows; with `groups`, rows sharing a group with them are left out of training.
    """
    idx = np.arange(len(df))
    if test_idx is not None:
        te = np.unique(np.asarray(test_idx, dtype=int))
        keep = np.ones(len(df), bool)
        if groups is not None:
            g = group_labels(df, groups)
            keep &= ~np.isin(g, g[te])
        keep[te] = False
        return np.flatnonzero(keep), te
    if groups is None:
        tr, te = train_test_split(idx, test_size=test_size, stratify=stratify)
    elif stratify is not None:
        n = max(2, round(1 / test_size))
        tr, te = next(StratifiedGroupKFold(n_splits=n, shuffle=True).split(idx, stratify, group_labels(df, groups)))
    else:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_size).split(idx, groups=group_labels(df, groups)))
    return np.sort(tr), np.sort(te)


def cv_folds(df: pd.DataFrame, folds: int = C.CV_FOLDS, groups: str | None = C.GROUPS, stratify=None) -> list:
    """List of (train, valid) index pairs over `df`.

    groups=None: KFold, or StratifiedKFold when `stratify` labels are given.
    groups=COLUMN: GroupKFold, or StratifiedGroupKFold when `stratify` is given.
    """
    idx = np.arange(len(df))
    if groups is None:
        cv = StratifiedKFold(folds, shuffle=True) if stratify is not None else KFold(folds, shuffle=True)
        return list(cv.split(idx, stratify))
    cv = StratifiedGroupKFold(folds, shuffle=True) if stratify is not None else GroupKFold(folds, shuffle=True)
    return list(cv.split(idx, stratify, group_labels(df, groups)))


def summary(df: pd.DataFrame | None = None) -> dict:
    """Compact JSON-able overview of the table."""
    df = load() if df is None else df
    X, mpd = features(df), target(df, "mpd")
    V = target(df, "curve")
    out = {"rows": len(df), "columns": df.shape[1]}
    if "title" in df:
        out["papers"] = int(df["title"].nunique())
    if "year" in df:
        out["years"] = [int(df["year"].min()), int(df["year"].max())]
    out.update({
        "features": len(C.FEATURES), "missing_per_feature": X.isna().sum()[lambda s: s > 0].to_dict(),
        "mpd_mW_cm2": {k: round(float(v), 1) for k, v in mpd.describe()[["min", "50%", "mean", "max"]].items()},
        f"high_mpd (>= {C.HIGH_MPD})": int((mpd >= C.HIGH_MPD).sum()),
        "curve": {"outputs": len(C.CURVE), "current_mA_cm2": [C.CURRENTS[0], C.CURRENTS[-1]],
                  "observed_points": int(V.notna().sum().sum()), "zero_volt_points": int((V == 0).sum().sum())},
    })
    return out
