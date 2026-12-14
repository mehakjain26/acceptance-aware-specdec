"""Why does speculation lose at high load when the step-time model says it shouldn't?

For every profiled K and every request rate, this lines up three views of the same
period:
  * what the benchmark measured (time per output token, TTFT, throughput),
  * what the scheduler saw (batch size, step time, share of steps with new prompts),
  * what vLLM's own log said (requests waiting, KV-cache usage).
It then compares the measured time per output token with what the cost model
predicts from the observed batch size and acceptance.

Usage (login node, vllm environment):
    python ~/specctl/diagnose_highload.py            # all K, all rates
    python ~/specctl/diagnose_highload.py --k 0 3    # just K=0 and K=3
Reads $RCAC_SCRATCH/profile/K<k>/ (rate*.json, steps.csv, windows.csv, serve.log).
Writes the table to ~/results/profile/diagnose_highload.csv as well.
"""
import argparse, csv, glob, json, os, re, statistics as st, sys, time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import costmodel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, nargs="*", default=None)
ap.add_argument("--dir", default=os.path.join(os.environ.get("RCAC_SCRATCH", "."), "profile"))
args = ap.parse_args()

RATE_ORDER = ["warmup", "rate1", "rate2", "rate4", "rate8", "rate16", "rate32", "rateinf"]
LOG_RE = re.compile(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d).*?Running: (\d+) reqs, "
                    r"Waiting: (\d+) reqs.*?KV cache usage: ([\d.]+)%")


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def log_stats(path, year):
    """(epoch time, running, waiting, kv %) from vLLM's periodic stats lines."""
    out, preempt = [], 0
    if not os.path.exists(path):
        return out, preempt
    with open(path, errors="replace") as f:
        for line in f:
            if "preempt" in line.lower():
                preempt += 1
            m = LOG_RE.search(line)
            if m:
                mo, d, h, mi, s = map(int, m.groups()[:5])
                t = time.mktime(datetime(year, mo, d, h, mi, s).timetuple())
                out.append((t, int(m[6]), int(m[7]), float(m[8])))
    return out, preempt


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


rows = []
for kdir in sorted(glob.glob(os.path.join(args.dir, "K*"))):
    m = re.search(r"K(\d+)$", kdir)
    if not m:
        continue
    k = int(m[1])
    if args.k is not None and k not in args.k:
        continue
    steps = [(float(r["wall_time"]), int(r["batch"]), int(r["decode_reqs"]),
              int(r["prefill_tokens"]), float(r["step_ms"]))
             for r in read_csv(os.path.join(kdir, "steps.csv"))]
    windows = read_csv(os.path.join(kdir, "windows.csv"))
    year = datetime.fromtimestamp(steps[0][0]).year if steps else datetime.now().year
    stats, preempt_lines = log_stats(os.path.join(kdir, "serve.log"), year)

    for name in RATE_ORDER:
        jpath = os.path.join(kdir, name + ".json")
        if not os.path.exists(jpath):
            continue
        res = json.load(open(jpath))
        end = os.path.getmtime(jpath)            # written when the benchmark finished
        start = end - float(res.get("duration", 0))
        seg = [s for s in steps if start <= s[0] <= end]
        win = [w for w in windows if start <= float(w["wall_time"]) <= end]
        log = [s for s in stats if start <= s[0] <= end]
        if not seg:
            continue

        acc = sum(int(w["accepted_tokens"]) for w in win)
        rej = sum(int(w["rejections"]) for w in win)
        alpha = acc / (acc + rej) if acc + rej else float("nan")
        e_k = costmodel.expected_tokens(k, alpha) if k and acc + rej else 1.0

        step_ms = [s[4] for s in seg]
        mixed = [s for s in seg if s[3] > 0]
        batch = mean([s[1] for s in seg])
        # Model view: a decoding request gains E(K) tokens per step of length step_ms
        predicted_tpot = st.median(step_ms) / e_k
        # What a request actually sits through: every step weighted by how many
        # requests were in it (busy, slow steps hold more requests)
        req_step_ms = sum(s[1] * s[4] for s in seg) / sum(s[1] for s in seg)
        rows.append({
            "K": k, "run": name,
            "tpot_ms": res.get("mean_tpot_ms"), "ttft_ms": res.get("mean_ttft_ms"),
            "out_tok_s": res.get("output_throughput"),
            "mean_batch": round(batch, 1),
            "max_batch": max(s[1] for s in seg),
            "median_step_ms": round(st.median(step_ms), 1),
            "mean_step_ms": round(mean(step_ms), 1),
            "mixed_step_share": round(len(mixed) / len(seg), 2),
            "mixed_step_ms": round(mean([s[4] for s in mixed]), 1) if mixed else "",
            "alpha": f"{alpha:.3f}" if k else "",
            "E_K": f"{e_k:.2f}",
            "pred_tpot_ms": round(predicted_tpot, 1),
            "req_weighted_step_ms": round(req_step_ms, 1),
            "pred_tpot_weighted_ms": round(req_step_ms / e_k, 1),
            "mean_waiting": round(mean([s[2] for s in log]), 1) if log else "",
            "max_waiting": max(s[2] for s in log) if log else "",
            "max_kv_pct": max(s[3] for s in log) if log else "",
        })
    if preempt_lines:
        print(f"K={k}: {preempt_lines} log lines mention preemption")

if not rows:
    sys.exit(f"No profiling results found in {args.dir}")

cols = list(rows[0])
widths = {c: max(len(c), *(len(f"{r[c]:.1f}" if isinstance(r[c], float) else str(r[c]))
                           for r in rows)) for c in cols}
fmt = lambda v: f"{v:.1f}" if isinstance(v, float) else str(v)
print("  ".join(c.rjust(widths[c]) for c in cols))
for r in rows:
    print("  ".join(fmt(r[c]).rjust(widths[c]) for c in cols))

out = os.path.expanduser("~/results/profile/diagnose_highload.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"\nSaved {out}")
print("Read it as: pred_tpot_ms close to tpot_ms -> the step-time model explains the run;"
      "\n            tpot_ms much larger -> time is lost outside decode steps "
      "(look at mixed steps, waiting requests and KV-cache usage).")
