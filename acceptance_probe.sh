#!/bin/bash
#SBATCH -A scholar
#SBATCH -p gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:40:00
#SBATCH -o probe_%j.out
#
# How much does the acceptance rate a move with sampling temperature?
# One server with fixed K = 3; chat and code prompts at several temperatures,
# 100 prompts each at 4 req/s. The scheduler logs accepted tokens and rejections,
# and summarize_probe.py turns them into a per condition.
# Usage: sbatch ~/specctl/acceptance_probe.sh
#        python ~/specctl/summarize_probe.py
source ~/specctl/common.sh
OUT=$RCAC_SCRATCH/probe
rm -rf $OUT && mkdir -p $OUT && cd $OUT
export SPEC_MODE=fixed SPEC_K=3 SPEC_WINDOW_LOG=$OUT/windows.csv

start_server 8500 --speculative-config "$SPEC_CONFIG" --scheduler-cls spec_scheduler.SpecScheduler
bench 8500 inf 30 warmup "${CHAT_DATA[@]}"

echo "condition,start,end" > segments.csv
run() {   # $1 = name, rest = dataset and sampling args
  local name=$1; shift
  echo "probe: $name"
  local t0=$(date +%s.%N)
  bench 8500 4 100 $name "$@"
  echo "$name,$t0,$(date +%s.%N)" >> segments.csv
}
run chat_default "${CHAT_DATA[@]}"                 # server default (model's generation config)
for T in 0 1.0 1.3 1.6; do run chat_t$T "${CHAT_DATA[@]}" --temperature $T; done
run code_default "${CODE_DATA[@]}"
for T in 0 1.0 1.3; do run code_t$T "${CODE_DATA[@]}" --temperature $T; done

kill $PID; wait $PID 2>/dev/null
mkdir -p ~/results/probe && rsync -a --exclude 'serve.log' $OUT/ ~/results/probe/
echo "done (results copied to ~/results/probe)"
