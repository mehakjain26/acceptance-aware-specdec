"""Summarize and plot the final experiment (Step 7).

Usage (login node, vllm environment):  python ~/specctl/plot_final.py
        FINAL_DIR=final_temp python ~/specctl/plot_final.py   # another experiment folder
Reads   $RCAC_SCRATCH/<FINAL_DIR>/<setup>/<workload>_rate<r>_rep<n>.json, windows.csv, segments.csv
Writes  final_summary.csv   every metric per setup, workload and rate (mean over runs)
        final_gap.csv       how much slower each setup is than the best one, per case
        final_tpot.png      time per output token vs load, chat and code side by side
        final_timeline.png  K chosen over time across one chat -> code switch
into $RCAC_SCRATCH/final, with copies in ~/results/final.
"""
import csv, glob, json, os, re, shutil, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FINAL_DIR = os.environ.get("FINAL_DIR", "final")
ROOT = os.path.join(os.environ["RCAC_SCRATCH"], FINAL_DIR)
TITLES = {"chat": "Chat (ShareGPT)", "code": "Code (HumanEval)",
          "hotchat": "Chat at temperature 1.6", "codeg": "Code, greedy"}
SHORT = {"chat": "chat", "code": "code", "hotchat": "hot chat", "codeg": "greedy code"}
SPECBENCH = {"summ": "Summarization (Spec-Bench)", "transl": "Translation (Spec-Bench)",
             "rag": "RAG (Spec-Bench)", "qa": "QA (Spec-Bench)", "mathr": "Math reasoning (Spec-Bench)"}
TITLES.update(SPECBENCH)
SHORT.update({k: v.split(" (")[0].lower() for k, v in SPECBENCH.items()})
SETUPS = ["nospec", "fixed3", "auto", "auto85", "ctrl"]
NAMES = {"nospec": "No speculation", "fixed3": "Fixed K = 3",
         "auto": "Auto-tuned table", "auto85": "Table tuned for code", "ctrl": "Acceptance-aware controller"}
COLORS = {"nospec": "#2a78d6", "fixed3": "#eb6834", "auto": "#1baf7a", "ctrl": "#eda100",
          "auto85": "#e87ba4"}
MARKERS = {"nospec": "o", "fixed3": "s", "auto": "D", "ctrl": "v", "auto85": "^"}
METRICS = ["mean_tpot_ms", "p99_tpot_ms", "mean_ttft_ms", "output_throughput"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.labelcolor": INK})

# ---------------------------------------------------------------- summary
runs = {}   # (setup, workload, rate) -> list of result dicts
for path in glob.glob(os.path.join(ROOT, "*", "*_rate*_rep*.json")):
    m = re.search(re.escape(FINAL_DIR) + r"/(\w+)/([a-z]+)_rate([^_]+)_rep\d+\.json$", path)
    if m:
        res = json.load(open(path))
        # A run where requests failed (e.g. the server died) is not a measurement
        expected = 164 if m[2].startswith("code") else 80 if m[2] in SPECBENCH else 200
        if res.get("completed", 0) < expected or not res.get("mean_tpot_ms"):
            print(f"SKIPPED {os.path.relpath(path, ROOT)}: only {res.get('completed', 0)}"
                  f"/{expected} requests completed")
            continue
        runs.setdefault((m[1], m[2], m[3]), []).append(res)
if not runs:
    raise SystemExit(f"No results under {ROOT}")
setups = [s for s in SETUPS if any(k[0] == s for k in runs)]
rates = sorted({k[2] for k in runs}, key=lambda r: float("inf") if r == "inf" else float(r))
# workloads in the order the experiment ran them
seen = []
for p in glob.glob(os.path.join(ROOT, "*", "segments.csv")):
    for row in csv.DictReader(open(p)):
        if row["segment"] not in seen:
            seen.append(row["segment"])
workloads = [w for w in seen if any(k[1] == w for k in runs)] + \
            sorted({k[1] for k in runs} - set(seen))

summary = {}
with open(os.path.join(ROOT, "final_summary.csv"), "w") as f:
    f.write("setup,workload,request_rate,runs," + ",".join(METRICS) + ",std_mean_tpot_ms\n")
    for (s, w, r), rs in sorted(runs.items()):
        vals = {m: st.mean(x[m] for x in rs) for m in METRICS}
        tp = [x["mean_tpot_ms"] for x in rs]
        vals["std"] = st.stdev(tp) if len(tp) > 1 else 0.0
        summary[(s, w, r)] = vals
        f.write(f"{s},{w},{r},{len(rs)}," + ",".join(f"{vals[m]:.2f}" for m in METRICS)
                + f",{vals['std']:.2f}\n")

# How much slower than the best setup, per workload and rate (mean TPOT)
with open(os.path.join(ROOT, "final_gap.csv"), "w") as f:
    f.write("workload,request_rate,best_setup," + ",".join(f"{s}_pct_slower" for s in setups) + "\n")
    print(f"\n% slower than the best setup (mean time per output token)")
    print(f"{'case':>12} " + " ".join(f"{s:>8}" for s in setups))
    worst = {s: 0.0 for s in setups}
    for w in workloads:
        for r in rates:
            cell = {s: summary[(s, w, r)]["mean_tpot_ms"] for s in setups if (s, w, r) in summary}
            if not cell:
                continue
            best = min(cell, key=cell.get)
            gaps = {s: 100 * (cell[s] / cell[best] - 1) for s in cell}
            for s in gaps:
                worst[s] = max(worst[s], gaps[s])
            f.write(f"{w},{r},{best}," + ",".join(f"{gaps.get(s, float('nan')):.1f}" for s in setups) + "\n")
            print(f"{w + ' @' + r:>12} " + " ".join(f"{gaps[s]:>8.1f}" if s in gaps else f"{'-':>8}" for s in setups))
    print(f"{'worst case':>12} " + " ".join(f"{worst[s]:>8.1f}" for s in setups))

# ---------------------------------------------------------------- TPOT chart
fig, axes = plt.subplots(1, len(workloads), figsize=(5.5 * len(workloads), 4.3), squeeze=False)
axes = axes[0]
x = list(range(len(rates)))
for ax, w in zip(axes, workloads):
    title = TITLES.get(w, w)
    for s in setups:
        pts = [(i, summary[(s, w, r)]["mean_tpot_ms"], summary[(s, w, r)]["std"])
               for i, r in enumerate(rates) if (s, w, r) in summary]
        if pts:
            xs, ys, es = zip(*pts)
            ax.errorbar(xs, ys, yerr=es, color=COLORS[s], marker=MARKERS[s], markersize=7,
                        linewidth=2, capsize=3, markeredgecolor="white",
                        markeredgewidth=1.5, label=NAMES[s])
    ax.set_title(f"{title}: mean time per output token (ms), lower is better",
                 fontsize=10, color=INK, loc="left")
    ax.set_xticks(x, ["max" if r == "inf" else r for r in rates])
    ax.set_xlabel("Request rate (requests/s)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=9)
fig.suptitle(f"One server, {' then '.join(SHORT.get(w, w) for w in workloads)} at each load. "
             "Qwen3-8B + Qwen3-0.6B draft, A40 "
             "(mean ± std over runs)", fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "final_tpot.png"), dpi=160)

# ---------------------------------------------------------------- timeline
def read_csv(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []

seg_rows = read_csv(os.path.join(ROOT, "ctrl", "segments.csv"))
pick = [r for r in seg_rows if r["rate"] == "4" and r["rep"] == "1"] or seg_rows[:2]
if len(pick) >= 2:
    # all segments of this rate and rep (two for chat -> code, five for Spec-Bench)
    t0, t_switch, t1 = float(pick[0]["start"]), float(pick[1]["start"]), float(pick[-1]["end"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9 if len(pick) <= 2 else 13, 5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    for s in ("auto", "auto85", "ctrl"):
        rows = [r for r in read_csv(os.path.join(ROOT, s, "windows.csv"))]
        if s != "ctrl":     # align the auto run to its own segment times
            segs = [r for r in read_csv(os.path.join(ROOT, s, "segments.csv"))
                    if r["rate"] == pick[0]["rate"] and r["rep"] == pick[0]["rep"]]
            if len(segs) < 2:
                continue
            off = float(segs[0]["start"]) - t0
        else:
            off = 0.0
        pts = [(float(r["wall_time"]) - off - t0, float(r["k_mean"])) for r in rows
               if t0 <= float(r["wall_time"]) - off <= t1]
        if pts:
            ax1.plot(*zip(*pts), color=COLORS[s], linewidth=2, label=NAMES[s])
    ctrl_rows = [r for r in read_csv(os.path.join(ROOT, "ctrl", "windows.csv"))
                 if t0 <= float(r["wall_time"]) <= t1 and r["alpha_est"]]
    if ctrl_rows:
        ax2.plot([float(r["wall_time"]) - t0 for r in ctrl_rows],
                 [float(r["alpha_est"]) for r in ctrl_rows], color=COLORS["ctrl"], linewidth=2)
    for ax in (ax1, ax2):
        for i, sg in enumerate(pick):          # shade every other segment
            if i % 2 == 1:
                ax.axvspan(float(sg["start"]) - t0, float(sg["end"]) - t0, color="#f1f0ec", zorder=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    for sg in pick:
        mid = (float(sg["start"]) + float(sg["end"])) / 2 - t0
        ax1.text(mid, 5.3, SHORT.get(sg["segment"], sg["segment"]), ha="center", color=MUTED)
    ax1.set_ylim(-0.3, 5.8)
    ax1.set_ylabel("Mean K per step")
    ax1.legend(frameon=False, fontsize=9, loc="lower right")
    ax1.set_title(f"Draft length chosen over time, {pick[0]['rate']} requests/s",
                  fontsize=10, color=INK, loc="left")
    ax2.set_ylabel("Controller's estimate of a")
    ax2.set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "final_timeline.png"), dpi=160)

backup = os.path.expanduser("~/results/" + FINAL_DIR)
os.makedirs(backup, exist_ok=True)
for name in ("final_summary.csv", "final_gap.csv", "final_tpot.png", "final_timeline.png"):
    if os.path.exists(os.path.join(ROOT, name)):
        shutil.copy(os.path.join(ROOT, name), backup)
print(f"\nWrote final_summary.csv, final_gap.csv, final_tpot.png, final_timeline.png in {ROOT} "
      f"(copies in {backup})")
