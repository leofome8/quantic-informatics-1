# Sample-accounted audit of evolutionary quantum architecture search

Code, configurations, instances and every result file behind the paper
"What evolutionary quantum architecture search buys when every sample is counted: a reproduction and an audit at N ≤ 20"
(L. A. Forero Mendoza et al.).

## Layout

| folder | contents |
| --- | --- |
| `code/` | state-vector simulator and arms (`qas_core2.py` main run, `qas_core3.py` later rounds, `qas_v5.py` v5 round), runners for each round, tuning scripts, the script that runs the authors' QCE code (`qce_original.py`), the 5% recomputation and the extended classical grids |
| `config/` | `frozen_config.json` (frozen before the main run, SHA-256 f5dbd8ed…) and `evo_config.json` (tuned engine, SHA-256 91f309d9…) |
| `instances/` | the 35 set partitioning instances of Svensson et al., as released with the QCE code |
| `data/` | main run (`confirmatoria.csv`, N ≤ 16; `n_grande.csv`, N = 18, 20), QCE re-implementation (`reproducao_qce.csv`), engine ablation |
| `v3/` | engine tuning, tuned rerun, fixed budget, tolerance check, runs of the authors' code (`qce_original.csv`) |
| `v5/` | results of the v5 round (mechanism of the QCE evaluation, architecture ablation), added when run |
| `extra/` | 5% recomputation on a second machine, extended classical grids and their rerun |
| `analysis/` | the scripts that compute every number, table and figure |
| `protocol/` | the dated internal protocol of the main run |

## Reproducing the tables and figures

    pip install -r requirements.txt
    python run_all.py

`run_all.py` runs the analysis scripts in order from the repository root and writes `out_*.csv` and the figures there.
Table 2: `out_T1_reproducao.csv`; Table 3: `v3/qce_original.csv` and `out_V5_E_criteria.csv`; Table 4: `out_C1_cluster_primary.csv`
and `out_C1_cluster_settings.csv`; Table 5: `out_R3_fixed_summary.csv` and `out_C2_fixed_cluster.csv`; Table S1: `out_C3_scaling_cluster.csv`;
Table S2: `out_T3_tests.csv`; design matrix (arm × family × N × shots × seeds × ceiling): `out_A6_design_matrix.csv`.

## Rerunning the experiments

Every run with real sampling is a deterministic function of its seed. `code/run_main_v2.py` (main run), `code/rodar_v3.py`
(v3 round), `code/rodar_v4.bat` with `code/qce_original.py` (authors' code) and `code/rodar_v5.py` (v5 round) take a
results folder and a number of processes. The runners refuse to start if a frozen configuration changes.

## The seeded estimator

    python code/check_seeded_estimator.py      # needs qiskit >= 1.0, < 2.0

shows that `qiskit.primitives.Estimator(options={"seed": 50, "shots": 1024})` returns the same value at every call,
exact expectation + 0.4864 standard errors, and that without the seed each call draws fresh noise.

## The authors' QCE code

It is not redistributed. `code/qce_original.py` downloads it from
github.com/brunooziel/quantum-circuit-evolutionary-framework-applied-on-set-partitioning-problem at commit b4ebe68 and runs it
under Qiskit 1.1.2, changing only the estimator's seed.

## Versions

Main run: Python [to fill], NumPy [to fill], pandas [to fill], cma [to fill] on the 24-core workstation; recomputation machine:
Python 3.13, NumPy 2.5.3, cma 4.6.0. Authors' code: Qiskit 1.1.2.

## Licence

[to choose, e.g. MIT for code and CC BY 4.0 for data]
