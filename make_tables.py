"""Reproduce the report's result tables from the summary CSVs in results/ (no GPU needed).

Usage:  python make_tables.py

Prints, for each experiment, how much slower each setup is than the best one at each
load (the "gap", in %), and each setup's worst gap. These are Tables 3 and 4 and the
Spec-Bench numbers in the report.
"""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"nospec": "No spec.", "fixed3": "Fixed K=3", "auto": "Chat table",
         "auto85": "Code table", "ctrl": "Controller"}
ORDER = ["nospec", "fixed3", "auto", "auto85", "ctrl"]


def load(name):
    with open(os.path.join(HERE, "results", name)) as f:
        rows = list(csv.DictReader(f))
    return {(r["workload"], int(float(r["request_rate"])), r["setup"]): float(r["mean_tpot_ms"])
            for r in rows}


def gap_table(title, data, workloads, rates, include_nospec_in_best=True):
    setups = [s for s in ORDER if any(k[2] == s for k in data)]
    print(f"\n{title}\n" + "case".ljust(16) + "".join(NAMES[s].rjust(12) for s in setups))
    worst = {s: 0.0 for s in setups}
    for wl in workloads:
        for rate in rates:
            vals = {s: data[(wl, rate, s)] for s in setups if (wl, rate, s) in data}
            pool = vals if include_nospec_in_best else {s: v for s, v in vals.items() if s != "nospec"}
            if not pool:
                continue
            best = min(pool.values())
            cells = []
            for s in setups:
                if s in vals:
                    g = 100 * (vals[s] / best - 1)
                    if s in pool:
                        worst[s] = max(worst[s], g)
                    cells.append(f"{g:12.1f}")
                else:
                    cells.append("-".rjust(12))
            print(f"{wl}, {rate}".ljust(16) + "".join(cells))
    print("worst case".ljust(16) + "".join(
        (f"{worst[s]:12.1f}" if (include_nospec_in_best or s != "nospec") else "-".rjust(12))
        for s in setups))


gap_table("Chat then code, % slower than the best setup (report Table 3)",
          load("chat_code_summary.csv"), ["chat", "code"], [2, 4, 8])
gap_table("Greedy code then hot chat (temperature 1.6) (report Table 4)",
          load("greedycode_hotchat_summary.csv"), ["codeg", "hotchat"], [2, 4])
tasks = ["mathr", "transl", "rag", "summ", "qa"]
gap_table("Spec-Bench, decreasing acceptance order, % slower than the fastest speculative setup",
          load("specbench_decreasing_summary.csv"), tasks, [2, 4, 8], include_nospec_in_best=False)
gap_table("Spec-Bench, alternating order, % slower than the fastest speculative setup",
          load("specbench_alternating_summary.csv"), tasks, [2, 4, 8], include_nospec_in_best=False)
