#!/bin/bash
#SBATCH -A scholar
#SBATCH -p gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -o profile_%j.out
#
# Step 4: measure step time vs batch size at a fixed K.
# Usage: for K in 0 1 2 3 4 5; do sbatch -J profK$K ~/specctl/profile.sh $K; done

K=${1:?usage: sbatch ~/specctl/profile.sh <K>}
source ~/specctl/common.sh
OUT=$RCAC_SCRATCH/profile/K$K
mkdir -p $OUT && cd $OUT
PORT=$((8300 + K))

export SPEC_MODE=fixed SPEC_K=$K SPEC_STEP_LOG=$OUT/steps.csv SPEC_WINDOW_LOG=$OUT/windows.csv
start_server $PORT --speculative-config "$SPEC_CONFIG" --scheduler-cls spec_scheduler.SpecScheduler

# Low to very high load, so the steps cover batch sizes from 1 to about 250
bench $PORT inf 30 warmup "${CHAT_DATA[@]}"
for RATE in 1 2 4 8 16 32; do
  bench $PORT $RATE 150 rate$RATE "${CHAT_DATA[@]}"
done
bench $PORT inf 256 rateinf "${CHAT_DATA[@]}"

kill $PID; wait $PID 2>/dev/null
mkdir -p ~/results/profile/K$K
rsync -a --exclude 'serve.log' $OUT/ ~/results/profile/K$K/
echo "done: $(($(wc -l < $OUT/steps.csv) - 1)) steps logged (copied to ~/results/profile/K$K)"
