"""Summarize the Step 3 log: one row per forced K phase.

Usage: python ~/specctl/summarize_step3.py $RCAC_SCRATCH/step3/forced_k_log.csv
"""
import csv, sys
from collections import OrderedDict

rows = list(csv.DictReader(open(sys.argv[1])))
phases = OrderedDict()
mismatches = 0
prev_phase = None
for r in rows:
    first_after_switch = r["phase_k"] != prev_phase
    prev_phase = r["phase_k"]
    # Skip empty windows, windows spanning a switch, and the first window after a
    # switch: under async scheduling, drafts made in the last step of the previous
    # phase are only verified in the next step, so they spill into that window.
    if (not r["steps"] or int(r["steps"]) == 0 or r["crosses_phase_change"] == "1"
            or first_after_switch):
        continue
    key = r["phase_k"]
    if r["scheduled_k"] not in ("", key):
        mismatches += 1
    p = phases.setdefault(key, dict(windows=0, steps=0, batch=0.0, step_ms=0.0, ms_n=0,
                                     req=0, acc=0, rej=0))
    s = int(r["steps"])
    p["windows"] += 1
    p["steps"] += s
    p["batch"] += float(r["mean_batch"]) * s
    if r["mean_step_ms"]:
        p["step_ms"] += float(r["mean_step_ms"]) * s
        p["ms_n"] += s
    p["req"] += int(r["req_steps_with_drafts"])
    p["acc"] += int(r["accepted_tokens"])
    p["rej"] += int(r["rejections"])

print(f"{'K':>3} {'windows':>8} {'steps':>7} {'mean batch':>11} {'step ms':>8} "
      f"{'drafted':>8} {'accept len':>11} {'alpha':>6}")
for k, p in phases.items():
    acc_len = f"{1 + p['acc'] / p['req']:.2f}" if p["req"] else "-"
    alpha = f"{p['acc'] / (p['acc'] + p['rej']):.3f}" if p["acc"] + p["rej"] else "-"
    step_ms = f"{p['step_ms'] / p['ms_n']:.1f}" if p["ms_n"] else "-"
    print(f"{k:>3} {p['windows']:>8} {p['steps']:>7} {p['batch'] / p['steps']:>11.1f} "
          f"{step_ms:>8} {p['req']:>8} {acc_len:>11} {alpha:>6}")
print(f"\nWindows where vLLM scheduled a different K than forced: {mismatches}")
