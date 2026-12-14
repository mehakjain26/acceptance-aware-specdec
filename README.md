# Acceptance-Aware Speculative Decoding for vLLM

**Mehak Jain · ML Systems Co-Design, Track 2 project (improving an existing open-source project)**

vLLM's dynamic speculative decoding chooses the draft length K from a static table indexed only by batch size. This project adds a controller that also uses **acceptance**: how often the draft model's guesses are accepted.

At every scheduling step the controller does two things:

1. It estimates the per-token acceptance rate `a` from vLLM's own accepted-token counts:
   - `a = accepted / (accepted + rejections)`, smoothed over about 20 steps.
2. It picks the K that gives the most expected tokens per millisecond:
   - **best K = argmax over K of E(K; a) / T(B, K)**
   - `E(K; a) = 1 + a + … + a^K` is the expected tokens per step (the benefit).
   - `T(B, K)` is the profiled step time at batch size B and draft length K (the cost).

The controller is a custom scheduler class, loaded with vLLM's `--scheduler-cls` option, so **vLLM itself is not modified**.

**Main result.** Setup: one A40, Qwen3-8B target model, Qwen3-0.6B draft model, chat then code traffic on one server, 2–8 requests/s.

| Setup | Worst gap to the best setup |
|---|---|
| Controller | 2.9% |
| Fixed K = 3 | 8.8% |
| Table tuned for chat | 6.1% |
| Table tuned for code | 21.6% |

- The controller's overhead is at most 0.8%.
- With a larger acceptance shift (greedy code, then chat at temperature 1.6), the static tables lose 15–36%.
- On five Spec-Bench tasks, the controller's worst gap is 3.4%, against 8–24% for the static tables.

## Repository layout

| File | What it does |
|---|---|
| `spec_scheduler.py` | **The controller.** A subclass of vLLM's `AsyncScheduler` with four modes, chosen by the `SPEC_MODE` variable (details below): `fixed`, `table`, `controller` and `pattern`. It logs every step. |
| `costmodel.py` | Shared helpers: E(K; a), loading the cost model, interpolating T(B, K), best K. |
| `common.sh` | Shared settings: model, datasets, the vLLM server command, the benchmark command. |
| `profile.sh` | Step 1. Profiles step time at one fixed K (run once for each K = 0…5). |
| `build_cost_model.py` | Builds `cost_model.json` (mean step time per batch size) and an auto-tuned table for a given `--alpha`. |
| `run_experiment.sh` | Main experiment. Runs one setup on one server, with workloads back to back at 2/4/8/16 requests/s. |
| `plot_final.py` | Summarizes the benchmark results into `final_summary.csv`, `final_gap.csv` and plots. |
| `make_tables.py` | Reproduces the report's result tables from the CSVs in `results/`. Needs no GPU. |
| `acceptance_probe.sh`, `probe_workloads.sh`, `summarize_probe.py`, `filter_sharegpt.py` | Measure acceptance `a` per workload at fixed K = 3. |
| `step3.sh`, `forced_k_scheduler.py`, `summarize_step3.py` | Feasibility test: change K on a live server (K = 5 → 1 → 0 → 3) and check that vLLM applies each K. |
| `diagnose_highload.py` | Diagnostic: compares measured time per output token at high load with what the cost model predicts. |
| `results/` | Measured data behind the report (see below). |

The `SPEC_MODE` values in `spec_scheduler.py`:

| Mode | Behaviour |
|---|---|
| `fixed` | Uses `SPEC_K` at every batch size. Used for profiling and the fixed-K baseline. |
| `table` | Uses a static table read from `SPEC_TABLE`. |
| `controller` | The acceptance-aware controller. |
| `pattern` | A test mode that cycles through set values of K. |

### Data in `results/`

| File | Contents |
|---|---|
| `chat_code_summary.csv` | Chat (ShareGPT, 200 prompts) then code (HumanEval, 164), five setups, 2–16 requests/s, two runs each. |
| `greedycode_hotchat_summary.csv` | Greedy HumanEval then ShareGPT at temperature 1.6, five setups, two runs each. |
| `specbench_decreasing_summary.csv` | Five Spec-Bench tasks served in decreasing order of acceptance, all five setups. |
| `specbench_alternating_summary.csv` | The same tasks in alternating order; chat table, code table and controller only. |
| `cost_model.json` | Profiled mean step time T(B, K) for K = 0…5 (A40, Qwen3-8B with Qwen3-0.6B draft), built with `--stat mean --steps all`. This is the file the controller and both tables used. |
| `profile/K0` … `profile/K5` | Profiling logs, one folder per fixed K: `steps.csv` (one row per step: batch size, prompt tokens, K, step time) and `windows.csv` (accepted tokens and rejections per time window, which give the acceptance rate and tokens per step at each K). |
| `auto_table_chat_a072.json`, `auto_table_code_a085.json` | The static tables auto-tuned at a = 0.72 (chat) and a = 0.85 (code), in vLLM's `[[first_batch, last_batch, K], …]` format. |

### Raw data in `results/raw/`

Everything the summary files above were computed from: the benchmark client's JSON output for every run (one file per workload, rate and repetition, with per-request latencies) and the scheduler's logs (`windows.csv`, `segments.csv`, `steps.csv`). Server logs are left out.

| Folder | Experiment |
|---|---|
| `sweep/`, `sweep_code/` | Fixed K = 0, 1, 3, 5 on chat and on code, three runs each (report Table 1), run with `SPEC_MODE=fixed` on one server per K. `sweep_summary.csv` and `sweep_code_summary.csv` also give tokens per step at each K, used to check E(K; a). |
| `probe/`, `probe_workloads/` | Acceptance rate per workload at fixed K = 3 (report Table 2). |
| `final/`, `final_temp/`, `final_spec/`, `final_spec_alt/` | Chat then code; greedy code then hot chat; Spec-Bench in decreasing and alternating order. One folder per setup. |
| `step3/` | Forced-K test: K = 5 → 1 → 0 → 3 on a live server. |

Columns in the summary CSVs:

| Column | Meaning |
|---|---|
| `setup` | `nospec` = no speculation, `fixed3` = fixed K = 3, `auto` = chat table, `auto85` = code table, `ctrl` = controller |
| `workload` | The workload served |
| `request_rate` | Requests per second |
| `runs` | Number of runs averaged |
| `mean_tpot_ms`, `p99_tpot_ms` | Mean and P99 time per output token (ms) |
| `mean_ttft_ms` | Mean time to first token (ms) |
| `output_throughput` | Output tokens per second |
| `std_mean_tpot_ms` | Standard deviation of mean TPOT across runs |

Each row is the mean over runs of vLLM's benchmark output.

## Reproduce the result tables and the cost model (no GPU)

```bash
python3 make_tables.py

# Rebuild the cost model and the chat table from the profiling logs
python3 build_cost_model.py --dir results/profile --stat mean --steps all --alpha 0.72 --out /tmp/cm
# /tmp/cm/cost_model.json and /tmp/cm/auto_table.json match results/cost_model.json
# and results/auto_table_chat_a072.json; use --alpha 0.85 for the code table
```

To recompute the acceptance rates and regenerate the plots and timelines from the raw data (writes into the given folder):

```bash
PROBE_DIR=results/raw/probe_workloads python3 summarize_probe.py   # also results/raw/probe
RCAC_SCRATCH=$PWD/results/raw FINAL_DIR=final python3 plot_final.py                      # or final_temp, final_spec, final_spec_alt
```

`make_tables.py` prints the gap tables in the report:
- Table 3: chat then code.
- Table 4: greedy code then hot chat.
- The Spec-Bench worst gaps: 3.4% for the controller vs 8.1 / 9.3 / 24.0% for the chat table, fixed K = 3 and the code table in decreasing order, and 2.3% vs 7.0 / 21.8% in alternating order.

Gaps can differ from the report by 0.1 because of rounding.

## Environment

| Component | What we used |
|---|---|
| GPU | One NVIDIA A40 (48 GB). Experiments ran on Purdue's Scholar cluster under SLURM; the `#SBATCH` lines at the top of each script are Scholar-specific, so adjust or remove them elsewhere. |
| Software | Python 3.12 and **vLLM 0.34** |
| Models | `Qwen/Qwen3-8B` (target) and `Qwen/Qwen3-0.6B` (draft), from the Hugging Face Hub |

Setup steps:

```bash
# 1. Python environment with vLLM
python3 -m venv ~/vllm-venv
source ~/vllm-venv/bin/activate
pip install "vllm==0.34.*" pandas matplotlib datasets

# Optional: the scripts source ~/vllm_env.sh if it exists, so you can put the
# activation (and any module loads) there.
echo 'source ~/vllm-venv/bin/activate' > ~/vllm_env.sh

# 2. Code: the scripts expect this repository at ~/specctl
git clone https://github.com/mehakjain26/acceptance-aware-specdec ~/specctl

# 3. Scratch space for data and results (defaults to ~/scratch if RCAC_SCRATCH is unset)
export RCAC_SCRATCH=${RCAC_SCRATCH:-$HOME/scratch}
mkdir -p $RCAC_SCRATCH/data

# 4. Models and datasets (the scripts then run with HF_HUB_OFFLINE=1)
huggingface-cli download Qwen/Qwen3-8B
huggingface-cli download Qwen/Qwen3-0.6B
huggingface-cli download --repo-type dataset openai/openai_humaneval
wget -P $RCAC_SCRATCH/data \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
git clone https://github.com/hemingkx/Spec-Bench $RCAC_SCRATCH/data/Spec-Bench   # only for the Spec-Bench runs
```

Every vLLM server runs with these settings:

| Setting | Value |
|---|---|
| `--max-model-len` | 4096 |
| `--max-num-seqs` | 256 |
| Prefix caching | Off (`--no-enable-prefix-caching`) |
| Scheduling | Asynchronous (vLLM's default) |

Every speculative server also starts with a table that gives each K = 0…5 one entry near batch 256. This makes vLLM prepare CUDA graphs for every K. The scheduler then writes its own choices over that table; see `SPEC_CONFIG` in `common.sh`.

## Reproduce the experiments (GPU)

The commands below use `sbatch`. Without SLURM, run the same scripts with `bash`.

**1. Profile step time** (one job per K, about 30 minutes each):
```bash
for K in 0 1 2 3 4 5; do sbatch -J profK$K ~/specctl/profile.sh $K; done
```
Each job sends chat traffic at 1–32 requests/s plus a burst, so batch sizes cover 1 to about 250. It logs every step's batch size and duration to `$RCAC_SCRATCH/profile/K$K/steps.csv`.

**2. Build the cost model and the auto-tuned tables:**
```bash
# cost_model.json + chat table (auto_table.json) in $RCAC_SCRATCH/profile
python ~/specctl/build_cost_model.py --stat mean --steps all --alpha 0.72
# code table in $RCAC_SCRATCH/profile/a085
python ~/specctl/build_cost_model.py --stat mean --steps all --alpha 0.85 --out $RCAC_SCRATCH/profile/a085
```
Use `--stat mean --steps all`. This is the mean step time over every step, including the slow steps that also process new prompts, which every running request has to wait through. The script's defaults (median over decode-only steps) are the first version of the model, which chose K up to 19% too large under load; the report's Appendix A explains this.

To skip profiling, copy the files from `results/` into place:
- `cost_model.json` and `auto_table_chat_a072.json` into `$RCAC_SCRATCH/profile/`;
- `auto_table_code_a085.json` into `$RCAC_SCRATCH/profile/a085/`;
- rename both table files to `auto_table.json`.

**3. Measure acceptance per workload** (optional; one server at fixed K = 3):
```bash
sbatch ~/specctl/acceptance_probe.sh;  python ~/specctl/summarize_probe.py
sbatch ~/specctl/probe_workloads.sh;   PROBE_DIR=$RCAC_SCRATCH/probe_workloads python ~/specctl/summarize_probe.py
```

**4. Main experiments.** Each run uses one server per setup, with the workloads served back to back:
```bash
# Chat then code (report Figure 2, Table 3)
for S in nospec fixed3 auto auto85 ctrl; do sbatch -J exp_$S ~/specctl/run_experiment.sh $S; done

# Greedy code then hot chat (report Table 4, Figure 3)
for S in nospec fixed3 auto auto85 ctrl; do
  EXP_OUT=$RCAC_SCRATCH/final_temp/$S SEGMENTS="codeg hotchat" sbatch -J tmp_$S ~/specctl/run_experiment.sh $S
done

# Spec-Bench, decreasing acceptance order (report Section 4.4)
for S in nospec fixed3 auto auto85 ctrl; do
  EXP_OUT=$RCAC_SCRATCH/final_spec/$S SEGMENTS="mathr transl rag summ qa" REPS=1 sbatch -J sb_$S ~/specctl/run_experiment.sh $S
done
```

`run_experiment.sh` takes these environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `RATES` | Request rates to run | `"2 4 8 16"` |
| `REPS` | Repetitions per rate | `2` |
| `SEGMENTS` | Workloads to serve, in order | `"chat code"` |
| `HOT_T` | Temperature for `hotchat` | `1.6` |
| `EXP_OUT` | Output folder | `$RCAC_SCRATCH/final/<setup>` |
| `EXP_PORT` | Server port | per setup |

Each job takes about one hour.

**5. Summarize and plot:**
```bash
python ~/specctl/plot_final.py                       # chat then code
FINAL_DIR=final_temp python ~/specctl/plot_final.py  # greedy code then hot chat
FINAL_DIR=final_spec python ~/specctl/plot_final.py  # Spec-Bench
```
This writes `final_summary.csv` (the format of the files in `results/`), `final_gap.csv`, the TPOT plots and the K-over-time timelines.

## Controller settings

Set these as environment variables on the vLLM server process:

| Variable | Default | Meaning |
|---|---|---|
| `SPEC_MODE` | `fixed` | `fixed`, `table`, `controller` or `pattern` |
| `SPEC_K` | 3 | K for `fixed` mode |
| `SPEC_TABLE` | (none) | JSON table for `table` mode |
| `SPEC_COST_MODEL` | (none) | `cost_model.json` for `controller` mode |
| `SPEC_BETA` | 0.05 | Moving-average weight per step (about 20 steps) |
| `SPEC_PRIOR_ALPHA` | 0.7 | Starting estimate of `a` |
| `SPEC_PROBE_EVERY` | 50 | While K = 0, run one step at K = 1 every this many steps to re-measure `a` |
| `SPEC_STEP_LOG`, `SPEC_WINDOW_LOG` | (none) | CSV logs: one row per step, and one per time window with acceptance counts |

The table is rebuilt only when `a` moves by more than 0.005. On ties, the smaller K is preferred.

## Notes and limitations

- **Hardware dependence.** The cost model is specific to the GPU and the model pair. Re-profile (step 1) on other hardware.
- **Saturation.** At 16 requests/s on an A40, plain vLLM (no speculation) is faster than every speculative setup on chat. The same holds on long-prompt tasks (RAG and summarization) at 4–8 requests/s. Even at K = 0, the draft model and its KV cache stay loaded.
- **Missing controller runs.** The controller's runs at 16 requests/s on the chat/code and hot-chat workloads did not complete, so the report shows the controller at 2–8 requests/s on those workloads. It completed every Spec-Bench run.
