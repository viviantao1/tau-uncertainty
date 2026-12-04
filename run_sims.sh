#!/usr/bin/env bash
# Run sims.py for one or more configurations, logging each run.
#
# usage:   ./run_sims.sh                         (run in the foreground)
#          nohup ./run_sims.sh > logs/all.log 2>&1 &   (keeps running after you log out)

set -euo pipefail   # stop on any error, on unset variables, and on failures inside pipes

# ---------------------------------------------------------------- settings (edit these)
cd "$(dirname "$0")"          # run from the folder this script is in, so sims.py, cache/, results/ are found
THREADS=4                     # BLAS threads per run
OUTDIR=results
LOGDIR=logs
TAG=$(date +%Y%m%d_%H%M)      # timestamp, so reruns don't overwrite older results

COMMON_FLAGS="--save-spectra --class-mask"

# each entry: "<output name> <extra flags for that run>"
RUNS=(
  "f60_fg_noise_fixedpoint  --noise23 400 --noise353 600"
  "f60_93only_fixedpoint    --noise23 0   --noise353 0"
  # "f60_fg_noise_legacy    --noise23 400 --noise353 600 --reg-mode legacy --noisevar-mode 93"
  # "f60_fg_noise_white     --noise23 400 --noise353 600 --noisevar-mode white"   # old sigma^2 I NoiseVar
)

# ---------------------------------------------------------------- environment
export OMP_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS
# conda activate myenv        # uncomment if sims.py needs a specific environment

mkdir -p "$OUTDIR" "$LOGDIR"

# ---------------------------------------------------------------- runs
for run in "${RUNS[@]}"; do
  read -r name flags <<< "$run"            # first word -> name, the rest -> flags
  out="$OUTDIR/${name}_${TAG}.npz"
  log="$LOGDIR/${name}_${TAG}.log"

  echo "[$(date '+%F %T')] start $name -> $out"
  start=$SECONDS
  # $COMMON_FLAGS and $flags are deliberately unquoted so they split into separate arguments
  python sims.py "$out" $COMMON_FLAGS $flags > "$log" 2>&1
  echo "[$(date '+%F %T')] done  $name in $(( (SECONDS - start) / 60 )) min (log: $log)"
done

echo "all runs finished"
