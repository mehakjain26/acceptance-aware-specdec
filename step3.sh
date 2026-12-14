#!/bin/bash
#SBATCH -A scholar
#SBATCH -p gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -J step3
#SBATCH -o step3_%j.out
#
# Step 3: force K = 5 -> 1 -> 0 -> 3 (60 s each) while serving steady chat traffic,
# and log what vLLM actually did in each phase.

source ~/vllm_env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH=$HOME/specctl:$PYTHONPATH          # makes forced_k_scheduler importable
OUT=$RCAC_SCRATCH/step3
mkdir -p $OUT && cd $OUT
export FORCED_K_SCHEDULE="5:60,1:60,0:60,3:60"
export FORCED_K_LOG=$OUT/forced_k_log.csv
MODEL=Qwen/Qwen3-8B
PORT=8300

# num_speculative_tokens = 5 is the largest K allowed. The batch-size table gives each
# K in {5, 3, 1, 0} one entry up near max-num-seqs (256), so vLLM prepares CUDA graphs
# for every K at almost every batch size. The forced-K scheduler then overrides the
# table on every step.
SPEC='{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5,
       "num_speculative_tokens_per_batch_size": [[1, 253, 5], [254, 254, 3], [255, 255, 1], [256, 256, 0]]}'

vllm serve $MODEL --port $PORT --max-model-len 4096 --max-num-seqs 256 \
  --no-enable-prefix-caching --speculative-config "$SPEC" \
  --scheduler-cls forced_k_scheduler.ForcedKScheduler > serve.log 2>&1 &
PID=$!

for i in $(seq 120); do
  curl -sf localhost:$PORT/v1/models > /dev/null && break
  kill -0 $PID 2>/dev/null || { echo "server failed, see $OUT/serve.log"; exit 1; }
  sleep 5
done

# Steady chat load: 1000 prompts at 4 req/s = about 250 s, covering all four phases
vllm bench serve --model $MODEL --port $PORT --dataset-name sharegpt \
  --dataset-path $RCAC_SCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts 1000 --request-rate 4 --seed 0 \
  --save-result --result-dir $OUT --result-filename bench.json > bench.txt 2>&1

kill $PID; wait $PID 2>/dev/null
python $HOME/specctl/summarize_step3.py $OUT/forced_k_log.csv | tee summary.txt

mkdir -p ~/results/step3
rsync -a --exclude 'serve.log' $OUT/ ~/results/step3/
echo "done (results copied to ~/results/step3)"
