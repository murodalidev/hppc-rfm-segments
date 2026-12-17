#!/bin/bash
# run_all.sh - whole project with one command (Linux / macOS, conda env hppc active)
set -e
[ -f data/clean/day.npy ] || python src/prepare_data.py
[ -f data/synth_x20/day.npy ] || python src/make_synthetic.py --times 20

# 1. check: serial and MPI give the same result (real data)
python src/pipeline.py --mode serial --data data/clean --sklearn --tag check
mpiexec -n 4 python src/pipeline.py --mode mpi --data data/clean --tag check
python src/check_results.py --data data/clean

# 2. scaling test on the big synthetic shop (3 repeats, best is used)
python src/pipeline.py --mode serial --data data/synth_x20 --sklearn --tag scaling --repeat 3
for P in 1 2 4; do mpiexec -n $P python src/pipeline.py --mode mpi --data data/synth_x20 --tag scaling --repeat 3; done
python src/check_results.py --data data/synth_x20

# 3. tables and figures
python src/plots.py --data data/clean --tag scaling
