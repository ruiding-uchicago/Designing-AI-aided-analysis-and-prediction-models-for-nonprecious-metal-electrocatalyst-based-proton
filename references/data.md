# Data

One file, `data/npmc_pemfc.csv` (UTF-8, 140 rows × 176 columns, ~90 KB). Each row is one single-cell PEMFC test (H2 anode, O2 cathode feed) with a nonprecious-metal catalyst (NPMC) cathode, taken from 63 papers published 2010–2020. Load it with `npmc_pemfc.data.load()`. Empty cells are NaN and mean "not reported".

`data.RENAME` maps the long-form headers of the study's database to these column names, so `data.load(path)` also reads tables that use the long-form headers.

## Columns

Columns marked **feature** are the 26 model inputs (`config.FEATURES`). Targets are marked **target**.

**Provenance**

| column | meaning / unit | role |
|---|---|---|
| `title`, `year`, `sample` | source paper, publication year, catalyst label in that paper | kept for reference; not a model feature |
| `paper_type` | 1 = materials paper, 0 = fuel-cell paper | kept for reference; not a model feature |

**Metal content (weight fraction; Fe by ICP where reported)**

| column | meaning / unit | role |
|---|---|---|
| `fe_wt_frac`, `co_wt_frac` | Fe and Co content, weight fraction | **feature** |
| `pt_wt_frac`, `zn_wt_frac`, `mn_wt_frac`, `cu_wt_frac` | Pt, Zn, Mn and Cu content, weight fraction | kept for reference; not a model feature |
| `fe_wt_pct` | Fe content in wt% (100 × `fe_wt_frac`) | kept for reference; not a model feature |

**Elemental composition (XPS)**

| column | meaning / unit | role |
|---|---|---|
| `n_at_frac`, `o_at_frac`, `s_at_frac` | N, O, S content, atomic fraction | **feature** |
| `n_pyridinic_frac`, `n_pyrrolic_frac`, `n_graphitic_frac`, `n_oxidized_frac` | share of pyridinic + metal–N, pyrrolic, graphitic and oxidized N in total N; sum to 1 | **feature** |
| `n_pyridinic_at_frac`, `n_pyrrolic_at_frac`, `n_graphitic_at_frac`, `n_oxidized_at_frac` | the same N species as atomic fractions of the catalyst | kept for reference; not a model feature |
| `n_species_sum_at_frac` | sum of the four N-species atomic fractions | kept for reference; not a model feature |

**Precursors (amount used in the synthesis, as given in the source paper, mostly mg)**

All columns in this block are kept for reference; not model features.

| group | columns |
|---|---|
| recipe | `precursors` (text, precursors separated by `/`) |
| Fe sources | `prec_fec2o4_2h2o_mg`, `prec_fe_acac3_mg`, `prec_fe_no3_3_mg`, `prec_fe_no3_3_9h2o_mg`, `prec_fecl2_mg`, `prec_fecl3_mg`, `prec_fe_scn_3_mg`, `prec_feso4_7h2o_mg`, `prec_fe_ac_2_mg`, `prec_ferrocene_mg`, `prec_ferrocene_vapor_mg` (vapour diffusion), `prec_fe_phen3_clo4_2_mg` (tris(1,10-phenanthroline)iron(II) perchlorate), `prec_fe_powder_mg`, `prec_fepc_mg`, `prec_pfettpp_mg`, `prec_fetmppcl_mg`, `prec_fe_corrole_mg`, `prec_fe_acac3_2_mg` (second Fe(acac)3 column), `prec_hemin_mg` |
| other metal sources | `prec_zno_mg`, `prec_cotmpp_mg`, `prec_co_no3_2_6h2o_mg`, `prec_co_ac_2_mg`, `prec_cocl2_mg`, `prec_vitamin_b12_mg`, `prec_mn_ac_2_mg`, `prec_h2ptcl6_mg` |
| frameworks, N and C precursors | `prec_tmpp_mg`, `prec_zn_no3_2_6h2o_mg`, `prec_zncl2_mg`, `prec_imidazole_mg`, `prec_2_methylimidazole_mg`, `prec_h3btt_2hcl_mg`, `prec_zif8_commercial_mg`, `prec_furfuryl_alcohol_mg`, `prec_mpda_mg`, `prec_nicarbazin_mg`, `prec_ethylenediamine_mg`, `prec_ammonium_persulfate_mg`, `prec_pani_aniline_mg`, `prec_pan_powder_mg`, `prec_triethylenetetramine_mg`, `prec_polyimide_mg`, `prec_pmma_mg`, `prec_pyrrole_mg`, `prec_pan_pmaa_copolymer_mg`, `prec_mwcnt_mg`, `prec_cnf_mg`, `prec_pss_go_mg`, `prec_go_mg`, `prec_gnp_mg`, `prec_pei_mg`, `prec_c3n4_mg`, `prec_melamine_mg`, `prec_cyanamide_mg`, `prec_dicyandiamide_mg`, `prec_phenanthroline_mg` |
| carbon supports | `prec_vulcan_xc72r_mg`, `prec_kj600_acid_treated_mg`, `prec_kj600_mg`, `prec_bp2000_mg`, `prec_ec300_mg` |
| templates and additives | `prec_zno_2_mg` (ZnO as template), `prec_sba15_mg`, `prec_mmt_mg`, `prec_sio2_mg`, `prec_nacl_mg`, `prec_oms_mg`, `prec_ptfe_mg`, `prec_fe3o4_microspheres_mg`, `prec_zif_nc_mg`, `prec_ctab_mg`, `prec_f127_mg`, `prec_pvp_mg`, `prec_naoh_mg`, `prec_teos_mg`, `prec_pmpda_kj600_mg` |

**Heat treatment and acid wash**

| column | meaning / unit | role |
|---|---|---|
| `pyro1_nh3_T_C`, `pyro1_nh3_time_h` | first pyrolysis in NH3: °C, h | kept for reference; not a model feature |
| `pyro1_inert_T_C`, `pyro1_inert_time_h` | first pyrolysis in inert gas: °C, h | kept for reference; not a model feature |
| `pyro1_h2_T_C`, `pyro1_h2_time_h` | first pyrolysis in H2: °C, h | kept for reference; not a model feature |
| `ramp_C_min` | heating rate, °C min⁻¹ | kept for reference; not a model feature |
| `acid_wash`, `acid_conc_M`, `acid_wash_T_C`, `acid_wash_time_h` | acid wash (1 = yes), acid concentration (M), temperature (°C), time (h) | kept for reference; not a model feature |
| `pyro2_inert_T_C`, `pyro2_inert_time_h`, `pyro2_nh3_T_C`, `pyro2_nh3_time_h`, `pyro2_h2_T_C`, `pyro2_h2_time_h` | second pyrolysis in inert gas / NH3 / H2: °C, h | kept for reference; not a model feature |

**Structure**

| column | meaning / unit | role |
|---|---|---|
| `bet_m2_g` | BET surface area, m² g⁻¹ | **feature** |
| `micropore_frac`, `mesopore_frac`, `macropore_frac` | share of micropores (< 2 nm), mesopores (2–50 nm), macropores (> 50 nm); sum to 1 | **feature** |
| `raman_id_ig` | Raman I_D/I_G ratio | kept for reference; not a model feature |

**Half-cell tests (acidic electrolyte)**

| column | meaning / unit | role |
|---|---|---|
| `onset_V_rhe`, `half_wave_V_rhe` | ORR onset and half-wave potential, V vs. RHE | kept for reference; not a model feature |
| `durability_o2_mV_10k`, `durability_n2_mV_10k` | potential loss in potential cycling under O2 / N2, mV per 10 000 cycles | kept for reference; not a model feature |

**MEA and operation**

| column | meaning / unit | role |
|---|---|---|
| `membrane_um` | membrane thickness (Nafion 211 = 25, 212 = 50), µm | **feature** |
| `ionomer_catalyst_ratio` | ionomer / catalyst mass ratio in the cathode | **feature** |
| `cathode_loading_mg_cm2` | cathode NPMC loading, mg cm⁻² | **feature** |
| `anode_pt_mg_cm2` | anode Pt loading, mgPt cm⁻² | **feature** |
| `anode_pt_wt_frac` | Pt weight fraction of the anode Pt/C (0.2 = 20 wt%) | **feature** |
| `hotpress_T_C`, `hotpress_time_min`, `hotpress_P_MPa` | MEA hot pressing: °C, min, MPa | **feature** |
| `humidity_pct` | relative humidity of the feed gases, % | **feature** |
| `cell_T_C` | cell operating temperature, °C | **feature** |
| `h2_flow_ml_min`, `o2_flow_ml_min` | anode / cathode gas flow, mL min⁻¹ | **feature** |
| `back_pressure_MPa` | back pressure, MPa | **feature** |
| `membrane` | membrane product name (text) | kept for reference; not a model feature |
| `active_area_cm2` | active area of the MEA, cm² | kept for reference; not a model feature |
| `spray` | 1 = catalyst ink applied by spraying | kept for reference; not a model feature |

**Performance**

| column | meaning / unit | role |
|---|---|---|
| `mpd_mW_cm2` | maximum power density (MPD), mW cm⁻² | **target** (`mpd`, `high_mpd`) |
| `ocv_V`, `V_100` … `V_2800` | cell voltage at open circuit and at 100–2800 mA cm⁻² in 100 mA cm⁻² steps, V | **target** (`curve`) |
| `mpd_ge_700` | 1 if MPD ≥ 700 mW cm⁻² | kept for reference; not a model feature |
| `j_0p6V_mA_cm2`, `j_0p8V_mA_cm2` | current density at 0.6 V and 0.8 V, mA cm⁻² | kept for reference; not a model feature |

## Model feature vector

`config.FEATURES` has 26 columns: 13 catalyst properties (`config.CATALYST`: BET area, three pore shares, Fe, Co, N, O, S, four N-species shares) and 13 MEA and operating conditions (`config.MEA`). Their ranges are in SI Table S1.

## Targets

| task | definition | code |
|---|---|---|
| `high_mpd` | 1 if MPD ≥ 700 mW cm⁻² (`config.HIGH_MPD`), else 0; 45 of 140 rows are 1 | `data.target(df, "high_mpd")` |
| `mpd` | MPD, 286–1180 mW cm⁻² | `data.target(df, "mpd")` |
| `curve` | the 29 voltages `config.CURVE` at currents `config.CURRENTS` (0, 100, …, 2800 mA cm⁻²) | `data.target(df, "curve")` |

The 700 mW cm⁻² bar follows the US DOE target for NPMC MEAs (0.88 V at 44 mA cm⁻², met by a (CM+PANI)-Fe-C cathode that delivered about 700 mW cm⁻²).

Voltages: 4057 of the 140 × 29 entries are reported. A voltage of 0 (177 entries) marks a current the cell does not reach.

## Missing values

Missing inputs are filled with the column median inside each model pipeline; missing voltages are masked in the loss. `python -m npmc_pemfc info` lists the missing count per feature.

## Own data

Own table with the same column names → `data.load(path)` → pass `df=` to `classify.fit` / `regress.benchmark` / `curves.fit`. On the command line, `python -m npmc_pemfc --data PATH <command>` does the same.
