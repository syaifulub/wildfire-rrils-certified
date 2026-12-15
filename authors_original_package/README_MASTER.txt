MASTER REPRODUCIBILITY PACKAGE
==============================

Paper: Dynamic Heterogeneous Resource Allocation for Wildfire Suppression: A Multi-Scale Simulation-Optimization Framework with Exact OR and Heuristic Benchmarks

Main file
---------
Wildfire_RRILS_All_Experiments_Master.ipynb

Experiments covered
-------------------
E0  Canonical exact OR benchmark: Direct MIP, Greedy LBBD, Exact LBBD, ILS M&A22.
E1  Final 8-method multi-scale dynamic benchmark: 2880 episodes.
E2  Clean RR-ILS ablation: 1440 episodes.
E3  Exact H=1 RR-ILS validation: 15 states, 450 RR-ILS runs.
E4  NFE sensitivity: 1680 iterative-method episodes plus Greedy references.
E5  Candidate-set sensitivity: 1440 episodes.

The notebook is self-contained: it writes the exact Python modules used by the experiments and can regenerate the result files. It defaults to RUN_MODE='paper'. A smoke mode is included only for debugging.

Reference_results contains the already generated final CSV/figure outputs used for manuscript drafting. Runtime values may change across machines; paired objective/loss results are controlled by deterministic seeds and common random numbers.
