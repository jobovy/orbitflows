#!/bin/bash
# One 2-hour, 1-GPU job of the deep float64 flow; submit it again to continue.
#   cd <clone>/prototype_3d && sbatch [cluster options] h100_job.sh
# Needs only torch and numpy (no galpy). Writes results/h100_*_L96W32.{pt,json}.
#SBATCH --job-name=symflow
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
set -e
PY=${PY:-python}; L=${L:-96}; W=${W:-32}; EPS=${EPS:-0.25}; CHUNK=${CHUNK:-32768}
T1=${T1:-2700}; T2=${T2:-3600}; T=${T:-6300}; EXTRA=${EXTRA:-}; D=${D:-cuda}
E=results/h100_energy_L${L}W${W}; A=results/h100_action_L${L}W${W}
run() { $PY -u train.py "$@" --device $D --chunk $CHUNK --every 10 $EXTRA; }
if [ -f $A.pt ]; then run $A --resume $A.pt --eps $EPS --time $T
elif [ -f $E.pt ]; then run $A --resume $E.pt --eps $EPS --time $T
else run $E --L $L --W $W --time $T1; run $A --resume $E.pt --eps $EPS --time $T2; fi
