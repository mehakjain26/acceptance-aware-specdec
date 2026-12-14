"""Build the controller's cost model and the auto-tuned table from profiling logs.

Usage (login node, vllm environment):
    python ~/specctl/build_cost_model.py --alpha 0.72
Reads   $RCAC_SCRATCH/profile/K<k>/steps.csv   (one row per scheduler step)
Writes  $RCAC_SCRATCH/profile/cost_model.json  step time vs batch size, per K
        $RCAC_SCRATCH/profile/auto_table.json  best K per batch size at a fixed alpha
        $RCAC_SCRATCH/profile/cost_model.png   the step-time curves
"""
import argparse, csv, glob, json, os, re, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import costmodel  # noqa: E402

EDGES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 257]
MIN_SAMPLES = 5

ap = argparse.ArgumentParser()
ap.add_argument("--alpha", type=float, default=0.72,
                help="acceptance rate the auto-tuned table is built for (chat: 0.72)")
ap.add_argument("--max-batch", type=int, default=256)
ap.add_argument("--steps", choices=["decode", "all"], default="decode",
                help="decode: only steps with no prompt processing (default); "
                     "all: every step, so the average cost of prompt processing at "
                     "that load is included")
ap.add_argument("--dir", default=os.path.join(os.environ.get("RCAC_SCRATCH", "."), "profile"))
ap.add_argument("--stat", choices=["median", "mean"], default="median",
                help="median: typical step; mean: also counts the occasional slow step "
                     "(prompt processing), which every running request has to wait through")
ap.add_argument("--out", default=None, help="output folder (default: same as --dir)")
args = ap.parse_args()
args.out = args.out or args.dir
os.makedirs(args.out, exist_ok=True)

model = {}
print(f"Using {args.steps} steps, {args.stat} step time per batch-size bin")
print(f"{'K':>2} {'steps':>13} {'batch range':>12}  step ms at batch 1 / 16 / 64 / 128")
for path in sorted(glob.glob(os.path.join(args.dir, "K*", "steps.csv"))):
    k = int(re.search(r"K(\d+)", path)[1])
    samples = []
    for r in csv.DictReader(open(path)):
        # pure decode steps of this K only (prefill chunks make a step slower)
        if int(r["k_next"]) == k and (args.steps == "all" or int(r["prefill_tokens"]) == 0):
            samples.append((int(r["batch"]), float(r["step_ms"])))
    xs, ys = [], []
    for lo, hi in zip(EDGES, EDGES[1:]):
        group = [s for s in samples if lo <= s[0] < hi]
        if len(group) >= MIN_SAMPLES:
            xs.append(st.median(b for b, _ in group))
            ys.append((st.median if args.stat == "median" else st.mean)(ms for _, ms in group))
    if len(xs) < 2:
        print(f"K={k}: not enough decode steps ({len(samples)}), skipped")
        continue
    model[k] = (xs, ys)
    pts = [f"{costmodel.step_ms(model, k, b):.1f}" for b in (1, 16, 64, 128)]
    print(f"{k:>2} {len(samples):>13} {xs[0]:>5.0f}-{xs[-1]:<6.0f}  {' / '.join(pts)}")

if 0 not in model:
    sys.exit("The cost model needs K=0 (no speculation) to be profiled.")

out = {"step_ms": {str(k): {"batch": xs, "ms": ys} for k, (xs, ys) in model.items()}}
with open(os.path.join(args.out, "cost_model.json"), "w") as f:
    json.dump(out, f, indent=1)

table = costmodel.step_ms_table(model, args.max_batch)
lookup = costmodel.lookup_for_alpha(table, args.alpha, sorted(model), args.max_batch)
ranges = costmodel.lookup_to_ranges(lookup)
with open(os.path.join(args.out, "auto_table.json"), "w") as f:
    json.dump(ranges, f)
print(f"\nAuto-tuned table for alpha={args.alpha}: {ranges}")
for a in (0.5, 0.72, 0.85):
    r = costmodel.lookup_to_ranges(costmodel.lookup_for_alpha(table, a, sorted(model), args.max_batch))
    print(f"  (for comparison, alpha={a}: {r})")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
    markers = ["o", "s", "^", "D", "v", "P"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, k in enumerate(sorted(model)):
        xs, ys = model[k]
        ax.plot(xs, ys, color=colors[i % 6], marker=markers[i % 6], linewidth=2,
                markersize=6, markeredgecolor="white",
                label="No speculation" if k == 0 else f"K = {k}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Batch size (requests per step)")
    ax.set_title("Profiled decode step time (ms), Qwen3-8B + 0.6B draft, A40",
                 fontsize=10, loc="left")
    ax.grid(axis="y", color="#e4e3de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "cost_model.png"), dpi=160)
except ImportError:
    pass
import shutil
backup = os.path.expanduser("~/results/profile/" + os.path.relpath(args.out, args.dir)).rstrip("/.")
os.makedirs(backup, exist_ok=True)
for name in ("cost_model.json", "auto_table.json", "cost_model.png"):
    if os.path.exists(os.path.join(args.out, name)):
        shutil.copy2(os.path.join(args.out, name), backup)
print(f"\nWrote cost_model.json, auto_table.json and cost_model.png in {args.out} "
      f"(copies in {backup})")
