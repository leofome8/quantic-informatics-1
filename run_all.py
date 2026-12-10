"""Regenerates every table and figure of the paper from the result files, run from the repository root:
    python run_all.py
Outputs (out_*.csv, fig*.png/pdf) are written to the repository root."""
import runpy, sys, time
STEPS = [
    ("analysis/analise.py", "Table 2 (reproduction), design summaries, Table S1 inputs"),
    ("analysis/analise_v3.py", "paired ratios, solved-fraction curves, composite currency (S4), design matrix"),
    ("analysis/analise_v3_bias.py", "estimator offset and noise on QCE mutation chains (Section 4.1)"),
    ("analysis/analise_v3_entropia.py", "entropy null model (Section 4.5)"),
    ("analysis/analise_v3_rodada.py", "tolerance check, tuned engine, fixed budget (Section 4.7)"),
    ("analysis/analise_v3_cluster.py", "Table 4 and Table S2 (instance as the unit)"),
    ("analysis/analise_v3_fixo_cluster.py", "fixed budget with the instance as the unit (Table 5)"),
    ("analysis/analise_v4_scaling.py", "Table S1 (scaling exponents)"),
    ("analysis/analise_v5.py", "censoring, conditional outcome, mixed model, ties, criteria, tabu cost, restricted means"),
    ("analysis/fig_v5.py", "Figures 1, 3 and 4"),
]
for path, what in STEPS:
    t = time.time()
    print(f"\n=== {path}: {what}", flush=True)
    sys.argv = [path]
    runpy.run_path(path, run_name="__main__")
    print(f"=== done in {time.time() - t:.0f} s", flush=True)
