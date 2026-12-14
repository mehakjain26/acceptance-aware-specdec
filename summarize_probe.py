"""Acceptance rate a for each condition of acceptance_probe.sh.

Usage: python ~/specctl/summarize_probe.py
       PROBE_DIR=$RCAC_SCRATCH/probe_workloads python ~/specctl/summarize_probe.py
Reads $RCAC_SCRATCH/probe/{segments.csv, windows.csv, <condition>.json}.
"""
import csv, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import costmodel  # noqa: E402

d = os.environ.get("PROBE_DIR") or os.path.join(os.environ.get("RCAC_SCRATCH", "."), "probe")
windows = list(csv.DictReader(open(os.path.join(d, "windows.csv"))))
print(f"{'condition':<15}{'a':>7}{'E(3)':>7}{'TPOT ms':>9}{'done':>6}   best K at batch 16 / 64")
for seg in csv.DictReader(open(os.path.join(d, "segments.csv"))):
    t0, t1 = float(seg["start"]), float(seg["end"])
    # skip the first window of a segment: under async scheduling it can still hold
    # drafts from the previous condition
    win = [w for w in windows if t0 + 1.0 <= float(w["wall_time"]) <= t1]
    acc = sum(int(w["accepted_tokens"]) for w in win)
    rej = sum(int(w["rejections"]) for w in win)
    res_path = os.path.join(d, seg["condition"] + ".json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    if acc + rej == 0:
        print(f"{seg['condition']:<15}  no drafts logged (did the benchmark fail? see "
              f"{seg['condition']}.txt)")
        continue
    a = acc / (acc + rej)
    best = ""
    cm_path = os.path.join(os.environ.get("RCAC_SCRATCH", "."), "profile", "cost_model.json")
    if os.path.exists(cm_path):
        cm = costmodel.load_cost_model(cm_path)
        table = costmodel.step_ms_table(cm, 256)
        best = " / ".join(str(costmodel.best_k(table, b, a, sorted(cm))) for b in (16, 64))
    print(f"{seg['condition']:<15}{a:>7.3f}{costmodel.expected_tokens(3, a):>7.2f}"
          f"{res.get('mean_tpot_ms', float('nan')):>9.1f}{res.get('completed', 0):>6}   {best}")
