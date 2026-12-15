# Certified one-step allocation of heterogeneous wildfire suppression resources

Code and data for the article

> S. Anam, N. E. Zamri, A. Zarkasi, H. Rasikhun.
> *Certified One-Step Allocation of Heterogeneous Wildfire Suppression Resources: When Do Search Quality and Look-Ahead Matter?*
> Submitted to *Computers & Operations Research*, 2026.

The repository holds the stochastic wildfire simulator and allocation methods, every episode-level result
behind the paper (more than 50,000 paired episodes), the analysis scripts that turn those episodes into the
tables and figures, and two notebooks:

| Notebook | What it does | Time |
|---|---|---|
| [`notebooks/01_reproduce_results.ipynb`](notebooks/01_reproduce_results.ipynb) | Recomputes every summary table and the three result figures of the paper from the stored episodes, and checks each regenerated table against the copy in `results/tables/`. | about 5 min |
| [`notebooks/02_quickstart_simulation.ipynb`](notebooks/02_quickstart_simulation.ipynb) | Runs the simulator: one decision epoch with its certificate (RR-ILS, marginal-gain greedy, Lagrangian bound, exact type-count MIP), then a few closed-loop episodes that reproduce stored episodes exactly. | a few minutes |

## Quick start

```bash
git clone https://github.com/syaifulub/wildfire-rrils-certified.git
cd wildfire-rrils-certified
python -m venv .venv && source .venv/bin/activate      # Python 3.13 was used
pip install -r requirements.txt
jupyter lab notebooks/
```

## Repository layout

```
src/                     simulator, methods, experiment drivers, analyses, figure scripts, tests (flat, so the modules import each other)
results/raw/             episode-level results (259 CSV/JSON files) -- the data of the paper
results/tables/          summary tables and LaTeX rows used in the manuscript
results/figures/         figures of the paper
data/Wildfire_RRILS_All_Experiment_Data/   the authors' earlier experiment data (E0-E4), used for runs 0-29 of the seven original methods
authors_original_package/                  the authors' original self-contained notebook that defines the simulator and the eight-method benchmark
notebooks/               the two notebooks above
```

## Code (`src/`)

| File | Content |
|---|---|
| `wildfire_multiscale_rrils_final.py`, `wildfire_rrils_clean_ablation.py`, `wildfire_exact_h1_rrils.py`, `wildfire_nfe_sensitivity.py`, `wildfire_candidate_sensitivity.py`, `wildfire_or.py`, `make_final8_figures.py` | The authors' original simulator and methods (Greedy, ILS-adapted, FPSO-inspired, PSO, GWO, DE, RH-PSO, RR-ILS), extracted unchanged from `authors_original_package/`. |
| `orig_ext.py` | Extension layer of the paper: one-step surrogate (`OrigSurrogate`), marginal-gain greedy (`mg_greedy`), type-count Lagrangian bound (`lagrangian_bound`), Exact-1S and the compact type-count MIP (`exact_onestep`, `exact_typecount`), RR-ILS with the MG start (`rr_ils_ext`), certificate-guided RR-ILS (`cg_rrils`), rollout, selective and split-sample rollout, flat UCB, look-ahead diagnostics, fleets of *m* resources, and the episode runner `episode(spec)`. |
| `v10_ext.py` | Custom fleets with up to seven types, generic type-count MIP, delta-optimal selection, L-best allocations, two-stage SAA look-ahead, preventive-deployment variant. |
| `v13_ext.py`, `v14_real.py` | Four alternative simulators, spatially correlated landscapes, and real landscapes from the Cell2Fire instances. |
| `v18_general.py`, `v19_general.py` | Emergency-medical fleet allocation (Section "Beyond wildfire suppression"). |
| `run_all_orig.py`, `run_v8.py` ... `run_v19.py` | Experiment drivers. They write to `results/raw/` (or to `$ORIG_OUT/raw`). |
| `analysis_v7.py` ... `analysis_v22_gapmodels_main.py` | Statistics and tables (Hodges-Lehmann, Wilcoxon, Holm/BH, GEE and Bayesian mixed models). |
| `analysis_keyfig_points.py`, `figure_keyfig_v10.py`, `figure_lookahead_v8.py`, `figure_robust_v13.py` | Figures 2, 3 and 4 of the paper. Figure 1 is a schematic. |
| `test_*.py` | Validation checks (stored episodes reproduced, surrogate equals the original objective, MIP equals set partitioning, ...). |

All paths default to this repository. Set `ORIG_OUT` to send new results elsewhere.

## Data (`results/raw/`)

One row per episode. Common columns:

| Column | Meaning |
|---|---|
| `grid`, `profile`, `run` | landscape size (10, 15, 20, 30), fire-severity profile (Moderate, Severe, Extreme), scenario seed |
| `algorithm`, `tag` | method and setting label |
| `fleet`, `misspec` | number of resources; decision-model misspecification level (0 = none) |
| `weighted_loss` | exposure-weighted burned value (primary outcome) |
| `burned_cells`, `burned_fraction`, `loss_per_node` | burned area measures |
| `containment_rate`, `containment_time` | share of contained fires; epoch at which no fire remained |
| `travel_effort` | total travel distance of the resources |
| `runtime_s`, `opt_time_s`, `epochs` | wall time of the episode and of the optimizer, number of decision epochs |
| `cert_gap_mean`, `cert_gap_max` | mean and maximum per-epoch certified gap (type-count Lagrangian bound) |

File families:

| Files | Experiment |
|---|---|
| `calibration_dev*.csv`, `chosen_params*.json` | calibration on development scenarios 1000-1009 |
| `main7_*`, `mainnew_*`, `v8main_*`, `v8main2s_*`, `v9ss_*` | main benchmark: 1200 test scenarios, 6 resources, 4 grids x 3 profiles |
| `loo_*`, `nested_*` | ablations of RR-ILS |
| `misspec{1,2,3}_*` | misspecified fire model |
| `lookahead_*`, `v8diag_*`, `v15diag_*`, `v16diag_*` | look-ahead sensitivity and diagnostics (`*_diag.csv`: one row per decision epoch) |
| `fleet*`, `v8fleet*`, `mip_scaling.csv`, `v9exact*`, `v10scaling.csv`, `v11budget.csv`, `v12neigh.csv` | fleet size, exact checks and scaling map |
| `v10delta*`, `v10saa_*`, `v10prev_*` | near-optimal selection, SAA look-ahead, preventive deployment |
| `v13_*`, `v15fuel_*`, `v17real_*` | robustness: five simulators x three landscape types, fuel mapping, real-landscape replication |
| `v18_general.csv`, `v19_general.csv`, `v19_exactcheck.csv` | emergency-medical fleet allocation |
| `exact_h1_*` | exact one-step states |

## Where each result of the paper comes from

| Paper | Files | Produced by |
|---|---|---|
| Table 4 (overall performance, 1200 scenarios) | `tables/overall.csv`, `allpairs.csv`, `family_*.csv`, `certificates.csv`, `v8_main_new.csv` | `analysis_v7.main_stats`, `analysis_v8.main_new` |
| Fig. 2 (certified gap vs. loss) | `figures/certified_gap_vs_loss.png`, `tables/v10_keyfig_points.csv` | `analysis_keyfig_points.py`, `figure_keyfig_v10.py` |
| Fleet results (12-24 resources) | `tables/fleet.csv`, `v8_fleet*.csv` | `analysis_v7.fleet_stats`, `analysis_v8.fleet_ext` |
| Gap-loss models (exploratory) | `tables/v20_*`, `v21_gap_models.csv`, `v22_gap_*` | `analysis_v20_gaplink.py`, `analysis_v21_gapmodels.py`, `analysis_v22_gapmodels_main.py` |
| Fig. 3 (look-ahead diagnostics) | `figures/lookahead_mechanism.png`, `tables/v8_diag_*` | `figure_lookahead_v8.py`, `analysis_v8.diag` |
| Fig. 4 and robustness section | `figures/robustness_worlds.png`, `tables/v13_robustness.csv`, `v15_*`, `v16_*`, `v17_*` | `analysis_v13.py`, `analysis_v15.py` (incl. `real_replication`), `figure_robust_v13.py` |
| Scaling map, near-optimal selection, SAA, preventive | `tables/v10_*.csv`, `v11_*`, `v12_*` | `analysis_v10.py` |
| Emergency-medical application | `tables/v18_general.csv`, `v19_general.csv` | `v18_general.py`, `v19_general.py` |

## Reproducibility check

`notebooks/01_reproduce_results.ipynb` regenerates 38 tables from the stored episodes: 33 are identical to the shipped
copies, and 5 differ only in bootstrap confidence intervals (at most 0.7 loss units, 0.3%), because those intervals were
computed before the bootstrap was seeded per call. Every point estimate, test, certificate and count is identical.
`notebooks/02_quickstart_simulation.ipynb` reruns 15 closed-loop episodes and reproduces the stored losses to
machine precision.

## Re-running the experiments

All experiments together took about 2 h on two cores (Intel Xeon 2.1 GHz, 8.4 GB). Each driver is resumable and
runs in phases, for example

```bash
cd src
NUMBA_NUM_THREADS=1 python run_all_orig.py A B      # calibration and main benchmark
NUMBA_NUM_THREADS=1 python run_v8.py K N            # new methods on the 1200 test scenarios
```

Paired results are deterministic (fixed seeds and common random numbers); runtimes depend on the machine.

**Real landscapes.** `run_v14.py`, `run_v15.py` and `run_v17.py` need the Cell2Fire example instances
(Pais et al. 2021, doi:10.3389/ffgc.2021.692706), which are not redistributed here. Download the `data/` folder
of the Cell2Fire repository and set `C2F_DATA` to it (default: `data/cell2fire/`). The episode results on these
landscapes are included, so the analyses run without them.

## Environment

Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 (HiGHS), pandas 3.0.5, Numba 0.68.1, statsmodels 0.15.0, matplotlib 3.11.
See `requirements.txt`.

## Citation

See `CITATION.cff`. Contact: Syaiful Anam, syaiful@ub.ac.id.
