#!/bin/bash
#SBATCH -A scholar
#SBATCH -p gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o experiment_%j.out
#
# Step 7: one setup on the shifting workload. At each request rate, the same server
# serves 200 chat prompts (ShareGPT) and then 164 code prompts (HumanEval), back to back.
# Usage: for S in nospec fixed3 auto ctrl; do sbatch -J exp_$S ~/specctl/run_experiment.sh $S; done
#
#   nospec  no speculative decoding (no draft model)
#   fixed3  K = 3 at every batch size
#   auto    auto-tuned table from profiling at chat's acceptance rate
#   auto85  the same method, but tuned for code's acceptance rate (a = 0.85)
#   ctrl    acceptance-aware controller

SETUP=${1:?usage: sbatch ~/specctl/run_experiment.sh <nospec|fixed3|auto|auto85|ctrl>}
RATES=${RATES:-"2 4 8 16"}
SEGMENTS=${SEGMENTS:-"chat code"}   # also: hotchat (chat at temperature HOT_T), codeg (greedy code),
                                   # Spec-Bench: summ, transl, rag, qa, mathr
HOT_T=${HOT_T:-1.6}
REPS=${REPS:-2}
source ~/specctl/common.sh
OUT=${EXP_OUT:-$RCAC_SCRATCH/final/$SETUP}   # EXP_OUT: write somewhere else (debug runs)
mkdir -p $OUT && cd $OUT
export SPEC_STEP_LOG=$OUT/steps.csv SPEC_WINDOW_LOG=$OUT/windows.csv

SPEC_ARGS=(--speculative-config "$SPEC_CONFIG" --scheduler-cls spec_scheduler.SpecScheduler)
case $SETUP in
  nospec) PORT=8400; SPEC_ARGS=() ;;
  fixed3) PORT=8401; export SPEC_MODE=fixed SPEC_K=3 ;;
  auto)   PORT=8403; export SPEC_MODE=table SPEC_TABLE=$RCAC_SCRATCH/profile/auto_table.json ;;
  auto85) PORT=8405; export SPEC_MODE=table SPEC_TABLE=$RCAC_SCRATCH/profile/a085/auto_table.json ;;
  ctrl)   PORT=8404; export SPEC_MODE=controller SPEC_COST_MODEL=$RCAC_SCRATCH/profile/cost_model.json ;;
  *) echo "unknown setup $SETUP"; exit 1 ;;
esac
PORT=${EXP_PORT:-$PORT}   # EXP_PORT: avoid clashing with another job on the same node
for f in ${SPEC_TABLE:-} ${SPEC_COST_MODEL:-}; do
  [ -f "$f" ] || { echo "missing $f (run profiling and build_cost_model.py first)"; exit 1; }
done

start_server $PORT "${SPEC_ARGS[@]}"
bench $PORT inf 30 warmup "${CHAT_DATA[@]}"

echo "segment,rate,rep,start,end" > segments.csv
for RATE in $RATES; do
  for REP in $(seq $REPS); do
    for SEG in $SEGMENTS; do
      echo "$SETUP rate=$RATE rep=$REP $SEG"
      T0=$(date +%s.%N)
      NAME=${SEG}_rate${RATE}_rep$REP
      case $SEG in
        chat)    bench $PORT $RATE 200 $NAME "${CHAT_DATA[@]}" ;;
        code)    bench $PORT $RATE 164 $NAME "${CODE_DATA[@]}" ;;
        hotchat) bench $PORT $RATE 200 $NAME "${CHAT_DATA[@]}" --temperature $HOT_T ;;
        codeg)   bench $PORT $RATE 164 $NAME "${CODE_DATA[@]}" --temperature 0 ;;
        summ|transl|rag|qa|mathr)          # Spec-Bench categories, 80 prompts each
                 declare -A CAT=([summ]=summarization [transl]=translation [rag]=rag [qa]=qa [mathr]=math_reasoning)
                 bench $PORT $RATE 80 $NAME --dataset-name spec_bench \
                   --dataset-path $RCAC_SCRATCH/data/Spec-Bench/data/spec_bench/question.jsonl \
                   --spec-bench-category ${CAT[$SEG]} --spec-bench-output-len 256 ;;
        *) echo "unknown segment $SEG"; exit 1 ;;
      esac
      echo "$SEG,$RATE,$REP,$T0,$(date +%s.%N)" >> segments.csv
    done
  done
done

kill $PID; wait $PID 2>/dev/null
BACKUP=~/results/$(basename $(dirname $OUT))/$(basename $OUT)
mkdir -p $BACKUP
rsync -a --exclude 'serve.log' $OUT/ $BACKUP/
echo "done (results copied to $BACKUP)"
