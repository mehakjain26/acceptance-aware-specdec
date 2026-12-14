#!/bin/bash
#SBATCH -A scholar
#SBATCH -p gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o probew_%j.out
#
# Acceptance rate a for candidate workloads, at fixed K = 3 and 4 req/s:
# English chat (reference), non-English ShareGPT subsets, code editing
# (InstructCoder), and five Spec-Bench categories. 100 prompts each (80 for Spec-Bench).
# Before submitting (login node): python ~/specctl/filter_sharegpt.py
#                                 git clone Spec-Bench into $RCAC_SCRATCH/data
#                                 and download InstructCoder (see the instructions)
# Usage: sbatch ~/specctl/probe_workloads.sh
#        PROBE_DIR=$RCAC_SCRATCH/probe_workloads python ~/specctl/summarize_probe.py
source ~/specctl/common.sh
OUT=$RCAC_SCRATCH/probe_workloads
rm -rf $OUT && mkdir -p $OUT && cd $OUT
export SPEC_MODE=fixed SPEC_K=3 SPEC_WINDOW_LOG=$OUT/windows.csv

start_server 8510 --speculative-config "$SPEC_CONFIG" --scheduler-cls spec_scheduler.SpecScheduler
bench 8510 inf 30 warmup "${CHAT_DATA[@]}"

echo "condition,start,end" > segments.csv
run() {   # $1 = name, rest = dataset args
  local name=$1; shift
  echo "probe: $name"
  local t0=$(date +%s.%N)
  bench 8510 4 ${N:-100} $name "$@"
  echo "$name,$t0,$(date +%s.%N)" >> segments.csv
}
run chat_en "${CHAT_DATA[@]}"
for L in zh ja ko ru; do
  F=$RCAC_SCRATCH/data/sharegpt_$L.json
  N=$(python -c "import json; print(len(json.load(open('$F'))))" 2>/dev/null || echo 0)
  if [ "$N" -ge 100 ]; then run chat_$L --dataset-name sharegpt --dataset-path $F
  else echo "skipping $L: only $N conversations"; fi
done
run codeedit --dataset-name hf --dataset-path likaixin/InstructCoder --hf-output-len 256
# Spec-Bench through vLLM's built-in loader, one category at a time (80 prompts each)
SPECBENCH=$RCAC_SCRATCH/data/Spec-Bench/data/spec_bench/question.jsonl
for C in translation summarization qa math_reasoning rag; do
  N=80 run spec_$C --dataset-name spec_bench --dataset-path $SPECBENCH \
    --spec-bench-category $C --spec-bench-output-len 256
done

kill $PID; wait $PID 2>/dev/null
mkdir -p ~/results/probe_workloads && rsync -a --exclude 'serve.log' $OUT/ ~/results/probe_workloads/
echo "done (results copied to ~/results/probe_workloads)"
