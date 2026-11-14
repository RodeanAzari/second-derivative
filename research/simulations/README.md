# Calibration simulation (prototype, 2026-11-08)

Prototype of the pipeline simulation study (CLAUDE.md §10c.5 M7, results in §10c.6). Not production code: rebuild it properly in `src/second_derivative/validation/simulation_study.py` with the real event counts, each candidate's real persistence, regime-switching nulls and the full discovery → replication → holdout chain.

- `sim_scoring.py`: synthetic weekly market (GARCH(1,1), Student-t shocks) and one persistent indicator per run (useless, or useful with true AUC 0.63 / 0.72 / 0.75). Computes the naive, Newey-West and circular-shift tests, block-bootstrap intervals and the Accuracy Score parts. Run: `python sim_scoring.py 1000 out.json` (about 7 minutes).
- `analyze_sim.py out.json`: false-positive rates, power, bootstrap coverage and Accuracy Score distributions (`results_score_and_tests.txt`).
- `sim_surrogates.py <dir with sim_scoring.py> 400 300 sur.json`: size and power of the IAAFT surrogate test vs the circular-shift test (`results_surrogates.txt`; `p<=min` is the share of runs at the smallest attainable p).

Seeds are fixed (20261108, 7, 99).
