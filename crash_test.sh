#!/bin/bash
#SBATCH -A scholar
#SBATCH -p gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -o crashtest_%j.out
#
# Which K changes does vLLM survive at large batch sizes?
# The server cycles K on a fixed pattern regardless of batch size, under heavy
# chat and code traffic (batches of ~100-200), and the job reports whether it crashed.
#   jump      K 2 -> 4 -> 2 every 15 steps       (+2 increases, async scheduling)
#   ramp      K 2 -> 3 -> 4 -> 3 -> 2            (only +1 steps, async scheduling)
#   jumpsync  same as jump, async scheduling off
# Usage: for V in jump ramp jumpsync; do sbatch -J ct_$V ~/specctl/crash_test.sh $V; done
VARIANT=${1:?usage: sbatch ~/specctl/crash_test.sh <jump|ramp|jumpsync>}
source ~/specctl/common.sh
OUT=$RCAC_SCRATCH/crashtest/$VARIANT
rm -rf $OUT && mkdir -p $OUT && cd $OUT
export SPEC_MODE=pattern SPEC_STEP_LOG=$OUT/steps.csv SPEC_WINDOW_LOG=$OUT/windows.csv
SCHED=(--scheduler-cls spec_scheduler.SpecScheduler)
case $VARIANT in
  jump)     PORT=8600; export SPEC_PATTERN="2:15,4:15" ;;
  ramp)     PORT=8601; export SPEC_PATTERN="2:10,3:5,4:10,3:5" ;;
  jumpsync) PORT=8602; export SPEC_PATTERN="2:15,4:15"
            SCHED=(--no-async-scheduling --scheduler-cls spec_scheduler.SyncSpecScheduler) ;;
  *) echo "unknown variant $VARIANT"; exit 1 ;;
esac

start_server $PORT --speculative-config "$SPEC_CONFIG" "${SCHED[@]}"
CRASHED=no
for ROUND in 1 2 3 4; do
  for RUN in "code 16 164" "chat 16 200" "code inf 164" "chat inf 200"; do
    set -- $RUN
    echo "round $ROUND: $1 at $2 req/s"
    if [ $1 = chat ]; then bench $PORT $2 $3 r${ROUND}_$1_$2 "${CHAT_DATA[@]}"
    else                   bench $PORT $2 $3 r${ROUND}_$1_$2 "${CODE_DATA[@]}"; fi
    if ! kill -0 $PID 2>/dev/null || grep -q "fatal error" serve.log; then
      CRASHED="yes, during round $ROUND ($1 at $2 req/s)"; break 2
    fi
  done
done
kill $PID 2>/dev/null; wait $PID 2>/dev/null

# K increases at large batch sizes (>= 64) that the server went through
awk -F, -v v=$VARIANT -v c="$CRASHED" '
  NR > 1 && prev != "" && $6 > prev && $2 >= 64 { up[$6 - prev]++ }
  NR > 1 { prev = $6; if ($2 > maxb) maxb = $2 }
  END {
    printf "%s: crashed: %s | largest batch %d | K increases at batch >= 64:", v, c, maxb
    for (d in up) printf " +%d x%d", d, up[d]; print ""
  }' steps.csv | tee result.txt
grep -m 3 "Assertion" serve.log | cut -c 1-300 >> result.txt
mkdir -p ~/results/crashtest/$VARIANT
rsync -a --exclude 'serve.log' $OUT/ ~/results/crashtest/$VARIANT/
