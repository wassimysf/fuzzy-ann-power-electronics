#!/usr/bin/env bash
# Reproduce the project results.
#   ./run_all.sh          quick: tables + all figures from the saved results (about 1 minute)
#   ./run_all.sh full     full: redesign, retrain and re-test everything (about 30-60 minutes on a laptop)
set -e
cd "$(dirname "$0")/code"
if [ "$1" == "full" ]; then
  python3 design_pi.py            # small-signal model, PI at the worst corner (printout)
  python3 tune_pi_robust.py       # robust PI over 81 corners          -> data/pi_gains.npy
  python3 freqresp.py             # model validation (sine injection)  -> data/freqresp.npy
  python3 tune.py pi              # PI tuned in simulation (PI-opt)    -> data/pi_opt.json
  python3 tune_flc3.py            # fuzzy PI shape optimisation        -> data/flc_robust.json
  python3 gen_id_data.py rand     # identification data, 80 converters -> data/id_data_rand.npy
  python3 narx2.py ../data/id_data_rand.npy 3 16 r3   # NARX: series-parallel then parallel LM
  python3 distill.py              # DAgger distillation of the ANN policy -> data/policy.npz
  python3 exp_bench.py            # benchmark transients               -> data/bench.pkl
  for c in PI PI-opt FLC ANN NN-MPC; do python3 exp_mc.py $c; python3 exp_mc.py $c noise; done
  python3 exp_pareto.py           # PI gain sweep vs intelligent controllers
  python3 narx_valid.py           # independent NARX validation run
fi
python3 tables.py                 # all result tables (printout)
python3 make_figs.py paper        # report figures (PDF)
python3 make_figs.py slide        # slide figures (PNG)
echo "Done. Figures are in ../figs"
