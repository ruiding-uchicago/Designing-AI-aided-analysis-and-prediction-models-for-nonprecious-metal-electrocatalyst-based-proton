# NPMC-PEMFC: Agent-Ready AI Models for Nonprecious-Metal-Catalyst Fuel Cells

Companion repository of *"Designing AI-Aided Analysis and Prediction Models for Nonprecious Metal Electrocatalyst-Based Proton-Exchange Membrane Fuel Cells"* (*Angew. Chem. Int. Ed.* **2020**, 59, 19175–19183, [doi:10.1002/anie.202006928](https://doi.org/10.1002/anie.202006928)).

## Purpose

Published research is increasingly read and reused by LLM agents, not only by people. We therefore refactored this study into an **agent skill**: the key takeaways of the workflow in a form an agent can load, execute and extend, together with the settings used for the published runs.

The most direct motivation is our ongoing effort to turn our past publications into agent skills. Our autonomous research system can then call them, in particular the **Autonomous Research Compiler (ARC)** ([code](https://github.com/ruiding-uchicago/Auto_Research_Compiler), [arXiv:2612.08604](https://arxiv.org/abs/2612.08604)). The design follows the [Agent Skills specification](https://agentskills.io/specification) and the emerging paper-to-skill practice exemplified by [SkillXiv](https://github.com/ADu2021/skillXiv).

**Preferred starting point.** All tabular data (one CSV table) and all code are here, organized for agents, so agents should use this repository first. The layout follows context-engineering practice ([Anthropic, 2025](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)): an agent should receive the smallest set of high-signal tokens, because models use long inputs unreliably ([Liu et al., 2024](https://arxiv.org/abs/2307.03172); [Hong et al., 2025](https://www.trychroma.com/research/context-rot)) and irrelevant context degrades reasoning ([Shi et al., 2023](https://arxiv.org/abs/2302.00093)). Agent skills address this through progressive disclosure ([Anthropic, 2025](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)). Agents still struggle to reproduce published work directly from research code ([Siegel et al., 2024](https://arxiv.org/abs/2409.11363)), whereas papers packaged as agent tools can reproduce their original results ([Miao et al., 2025](https://arxiv.org/abs/2509.06917)).

- **Progressive disclosure.** `SKILL.md` is a short entry point. Method details are in `references/` and are read only when a task needs them.
- **Lean by design.** Agents work best with compact context, so the methods run on one structured table in `data/` (~90 KB).
- **Executable methods.** `npmc_pemfc/` implements each stage as a small Python module with a CLI.
- **Settings in one place.** `npmc_pemfc/config.py` holds the feature lists, the classification bar, the CV folds, the published hyper-parameters and search grids of all models, the ANN architectures and the model used at each stage.

## Method

1. **Database.** 140 single-cell PEMFC tests with NPMC cathodes from 63 papers (2010–2020), 176 columns covering synthesis, catalyst characterization, half-cell tests, MEA fabrication and operation. The models use 13 catalyst properties (BET area, pore-size shares, Fe/Co/N/O/S content, N species from XPS) and 13 MEA fabrication and operating conditions. Its outputs are the maximum power density (MPD) and the polarization curve on a 0–2800 mA cm⁻² grid.
2. **Design heuristics.** A decision tree learns which conditions give MPD ≥ 700 mW cm⁻², the US DOE-referenced level for NPMC MEAs, and its rules are read as design guidance. An XGBoost classifier ranks all 26 inputs, comparing catalyst properties with operating conditions.
3. **MPD prediction.** Fifteen regression algorithms (linear, kernel, neighbour, tree and ensemble models) and a fully connected ANN are compared. Each is tuned by grid search with k-fold cross-validation; the ANN architecture is chosen from a CV map over hidden layers × neurons.
4. **Polarization-curve prediction.** The ANN output layer is widened to 29 voltages, so a single network predicts the whole I–V curve, and from it the power curve, for new catalyst/MEA conditions.

## Quick start

```bash
pip install -e '.[ann]'
python -m npmc_pemfc info
python -m npmc_pemfc classify --model dt
python -m npmc_pemfc regress --out mpd.pkl
python -m npmc_pemfc curves --out curve.pkl
```

## Layout

```
SKILL.md       agent entry point
references/    data dictionary and method pages
npmc_pemfc/    data, models, ann, evaluate, classify, regress, curves, config, CLI
data/          npmc_pemfc.csv
```

## License and citation

Code: MIT. Data: CC0. Please cite the [Angewandte Chemie article](https://doi.org/10.1002/anie.202006928) when using this work.
