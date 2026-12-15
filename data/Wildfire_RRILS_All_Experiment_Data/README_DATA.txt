Wildfire RR-ILS — Final Experiment Data Package

This archive contains the data and statistical-result tables supporting the final manuscript experiments.
No source code, notebooks, figures, or superseded development/pilot datasets are included, except the cited exact-OR scalability pilot under E0.

Folders
E0_Canonical_OR        Canonical exact OR benchmark and cited scalability pilot.
E1_Full_Multiscale     Final 8-method, 4-grid x 3-severity x 30-run benchmark (2880 episodes) and statistical summaries.
E2_Clean_Ablation      Clean nested RR-ILS ablation (1440 episodes) and component/statistical summaries.
E3_Exact_H1            Exact one-step validation: 15 states and 450 RR-ILS runs.
E4_NFE_Sensitivity     Objective-evaluation-budget sensitivity (1680 episodes) and contrasts.
E5_Candidate_Sensitivity Candidate-set-limit sensitivity (1440 episodes) and robustness/runtime summaries.

Important
- Use wildfire_final8_all_2880episodes.csv as the authoritative E1 raw dataset.
- Do not combine superseded 2520-episode or earlier development datasets with this package.
- E2 ILS-base is the structurally matched ablation baseline and is distinct from the external ILS-adapted comparator in E1.
- E3 validates the one-step allocation subproblem, not the full stochastic multi-period process.
