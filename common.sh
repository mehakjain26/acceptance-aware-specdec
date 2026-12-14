# Shared settings for profile.sh and run_experiment.sh (sourced, not run).
# Activate the Python environment that has vLLM (see README).
[ -f ~/vllm_env.sh ] && source ~/vllm_env.sh
# Scratch space for datasets, logs and results (RCAC_SCRATCH on Purdue clusters).
RCAC_SCRATCH=${RCAC_SCRATCH:-$HOME/scratch}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH=$HOME/specctl:$PYTHONPATH
# Give each job its own compile caches, so jobs running at the same time don't
# overwrite each other's files in ~/.cache (and don't fill the home quota).
JOBCACHE=$RCAC_SCRATCH/vllm_cache/${SLURM_JOB_ID:-local}
mkdir -p $JOBCACHE
export VLLM_CACHE_ROOT=$JOBCACHE/vllm TORCHINDUCTOR_CACHE_DIR=$JOBCACHE/inductor \
       TRITON_CACHE_DIR=$JOBCACHE/triton
MODEL=Qwen/Qwen3-8B
SHAREGPT=$RCAC_SCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json

# Every speculative setup starts vLLM the same way: up to K=5 drafts, and a startup
# table that gives each K = 5..0 one entry near max-num-seqs so vLLM prepares CUDA
# graphs for every K. The SpecScheduler then writes its own K choices over the table.
SPEC_CONFIG='{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5,
  "num_speculative_tokens_per_batch_size":
  [[1, 250, 5], [251, 251, 4], [252, 252, 3], [253, 253, 2], [254, 254, 1], [255, 256, 0]]}'
SERVE_COMMON=(--max-model-len 4096 --max-num-seqs 256 --no-enable-prefix-caching)
CHAT_DATA=(--dataset-name sharegpt --dataset-path $SHAREGPT)
CODE_DATA=(--dataset-name hf --dataset-path openai/openai_humaneval --no-stream
           --skip-chat-template --hf-output-len 256)

start_server() {   # $1 = port; remaining args go to vllm serve. Sets PID.
  local port=$1; shift
  vllm serve $MODEL --port $port "${SERVE_COMMON[@]}" "$@" > serve.log 2>&1 &
  PID=$!
  for i in $(seq 120); do
    curl -sf localhost:$port/v1/models > /dev/null && return 0
    kill -0 $PID 2>/dev/null || { echo "server failed, see $(pwd)/serve.log"; exit 1; }
    sleep 5
  done
  echo "server did not start within 10 min"; exit 1
}

bench() {   # $1 = port, $2 = request rate, $3 = prompts, $4 = result name, rest = dataset args
  local port=$1 rate=$2 n=$3 name=$4; shift 4
  vllm bench serve --model $MODEL --port $port "$@" --num-prompts $n \
    --request-rate $rate --seed 0 --save-result --result-dir $(pwd) \
    --result-filename $name.json > $name.txt 2>&1
}
