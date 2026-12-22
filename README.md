# Fuzzy Logic and Neural Networks for Power-Converter Control

A fair, robustness-verified comparison of four voltage controllers for a 24 V → 48 V, 200 W DC–DC boost converter:

| Controller | Idea |
| --- | --- |
| **PI (robust)** | Classic PI designed on a validated small-signal model to keep ≥ 45° phase margin at 81 operating corners |
| **Fuzzy PI (Mamdani)** | Incremental Mamdani controller (5 labels, 25 rules, min–max, centroid) that equals the robust PI near zero error and acts harder for large errors |
| **NN-MPC** | Model predictive control on a NARX neural model, trained series-parallel then in parallel mode with Levenberg–Marquardt and forward sensitivities |
| **ANN policy** | An 8-10-1 network distilled from the NN-MPC with DAgger; its structure guarantees zero steady-state error; 220 multiply–accumulates per step |

All controllers run on the same **cycle-by-cycle switched model** (50 kHz PWM, conduction losses, capacitor ESR, discontinuous conduction, one-period digital delay) and share the same inner current loop. They are tested on benchmark load and line steps, on a worst-case converter, and on **150 random converters never used in design** (L and C ±30 %, 18–30 V input, 25–100 % load), with and without sensor noise.

## Results

![Monte-Carlo results and noise trade-off](figs/fig_mc_slide.png)

| Controller | Stable (of 150) | Median IAE (V·ms) | 95th-pct. IAE (V·ms) | 95th-pct. dip (V) | MAC per step |
| --- | --- | --- | --- | --- | --- |
| PI (robust) | 150 | 4.02 | 10.66 | 2.98 | 4 |
| PI (tuned in simulation) | 150 | 1.63 | 4.49 | 1.90 | 4 |
| Fuzzy PI | 150 | 4.38 | 8.66 | 2.07 | ≈ 12 (look-up table) |
| NN-MPC | 150 | 1.85 | 5.35 | 1.12 | 67 328 |
| ANN policy | 150 | **0.65** | **1.48** | 1.26 | 220 |

- The fuzzy PI keeps the robust PI's local stability margins and cuts the 95th-percentile voltage dip by 31 %.
- The distilled ANN cuts the median error by 84 % and lies beyond the whole PI gain-sweep performance/noise frontier.
- Reported limitations: lightly damped ringing near 1 kHz at the extreme corner for the learned controllers, and lag on soft-start ramps that were absent from their training data.

![Benchmark transients](figs/fig_transients_slide.png)

The full write-up is in [`report_latex/report.pdf`](report_latex/report.pdf) (IEEE conference format).

## Quick start

```bash
pip install -r requirements.txt
./run_all.sh          # tables + all figures from the saved results (about 1 minute)
./run_all.sh full     # redesign, retrain and re-test everything (about 30-60 minutes)
```

Run scripts from the `code/` folder. On Windows, run the Python commands listed in `run_all.sh` one by one.

## Repository layout

```
code/          Python sources (simulation, controllers, training, experiments, figures)
data/          trained models and saved results used by the figures and tables
figs/          figures (PDF for the report, PNG for slides)
report_latex/  LaTeX source and PDF of the report
```

| Step | Script | Output |
| --- | --- | --- |
| Switched plant + inner current loop | `plant.py` | module |
| Small-signal model, robust PI over 81 corners | `design_pi.py`, `tune_pi_robust.py` | `data/pi_gains.npy` |
| Model validation (simulated network analyser) | `freqresp.py` | `data/freqresp.npy` |
| PI tuned in simulation | `tune.py pi` | `data/pi_opt.json` |
| Mamdani fuzzy PI and its shape optimisation | `controllers.py`, `tune_flc3.py` | `data/flc_robust.json` |
| Identification data (80 randomised converters) | `gen_id_data.py rand` | `data/id_data_rand.npy` (regenerated, not stored) |
| NARX: series-parallel then parallel-mode LM | `narx2.py ../data/id_data_rand.npy 3 16 r3` | `data/narx_par_r3.npz` |
| NN-MPC | `nnmpc.py` | module |
| DAgger distillation of the ANN policy | `distill.py` | `data/policy.npz` |
| Benchmark transients | `exp_bench.py` | `data/bench.pkl` |
| Monte Carlo (150 unseen cases), with noise | `exp_mc.py <name> [noise]` | `data/mc_*.pkl` |
| PI gain sweep vs intelligent controllers | `exp_pareto.py` | `data/pareto.pkl` |
| NN-MPC settings study | `mpc_grid.py` | console |
| Independent NARX validation run | `narx_valid.py` | `data/narx_valid.npy` |
| Figures and tables | `make_figs.py paper`, `make_figs.py slide`, `tables.py` | `figs/`, console |

`nnlib.py` is a self-contained multilayer perceptron with an analytic Jacobian and Levenberg–Marquardt training (Hagan & Menhaj, 1994); no deep-learning library is used. All random seeds are fixed.

## Author

Wassim Youssef, Master in Artificial Intelligence, ESIB, Saint-Joseph University of Beirut.
