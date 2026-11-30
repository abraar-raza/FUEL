"""Final figures: energy per token vs. performance, A100 vs H100, with latency SLOs.

Same layout as results.ipynb (rows = model x dataset, columns = P99 TTFT / P99 TBT / throughput),
plus a solid vertical line at each latency SLO:
  - P99 TBT  SLO = 100 ms, following Sarathi-Serve [7]
  - P99 TTFT SLO = 1 s,    following FUEL [10]
The x-axis of each latency panel always includes its SLO, so the line is visible in every row.

Run from anywhere:  python benchmarks/analysis/final_figures.py
Writes figures/final_grid_{H100,A100}.{png,pdf}.
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {  # gpu label -> (summarized results root, folder name used inside it)
    "H100": (os.path.join(HERE, "../H_100/results"), "H100-80GB-HBM3"),
    "A100": (os.path.join(HERE, "../A_100/results"), "A100-80GB-PCIe"),
}
OUT_DIR = os.path.join(HERE, "figures")

MODELS = {"Qwen2.5-3B-Instruct": "3B", "Qwen2.5-14B-Instruct": "14B"}
DATASETS = {"sharegpt": "ShareGPT", "arxiv": "Arxiv"}
ROWS = [("Qwen2.5-3B-Instruct", "sharegpt"), ("Qwen2.5-14B-Instruct", "sharegpt"),
        ("Qwen2.5-3B-Instruct", "arxiv"), ("Qwen2.5-14B-Instruct", "arxiv")]
CHUNKS = ["256", "512", "1024", "2048", "4096", "none"]

# muted pastels, one distinct hue per chunk size (no grays)
CHUNK_COLOR = {"256": "#e07b7b",    # pastel red
               "512": "#efa45f",    # pastel orange
               "1024": "#e58fb8",   # pastel pink
               "2048": "#9d8fd6",   # pastel lavender
               "4096": "#7fbf8e",   # pastel sage green
               "none": "#6f9fd4"}   # pastel blue
GPU_NAME = {"H100": "NVIDIA H100 80GB HBM3", "A100": "NVIDIA A100 80GB PCIe"}
CHUNK_LABEL = {c: ("no chunking" if c == "none" else f"chunk {c}") for c in CHUNKS}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# Latency SLOs (ms) and their short on-plot labels.
SLO = {
    "p99_ttft_ms": (1000.0, "SLO 1 s"),     # FUEL [10]
    "p99_tbt_ms": (100.0, "SLO 100 ms"),    # Sarathi-Serve [7]
}
SLO_COLOR = INK

# x-axis per column: (metric, label, log scale allowed?, Pareto frontier?)
COLUMNS = [
    ("p99_ttft_ms", "P99 TTFT (ms)", True, True),
    ("p99_tbt_ms", "P99 TBT (ms)", True, True),
    ("request_throughput_rps", "Request throughput (req/s)", False, False),
]
GPU_STYLE = {"H100": ("white", "-"), "A100": ("white", "--")}   # (marker edge color, frontier line style)


def load_runs():
    rows = []
    for gpu, (root, folder) in SOURCES.items():
        with open(f"{root}/sweep50/runs.csv") as fh:
            for r in csv.DictReader(fh):
                path = f"{root}/sweep50/{folder}/{r['model']}/chunk-{r['chunk']}/{r['dataset']}/seed{r['seed']}/metrics.json"
                with open(path) as mf:
                    lat = json.load(mf)["latency_ms"]
                rows.append(dict(
                    gpu=gpu, model=r["model"], dataset=r["dataset"], chunk=r["chunk"], seed=int(r["seed"]),
                    completed=int(r["completed"]), failed=int(r["failed"]),
                    request_rate=float(r["request_rate"]), request_throughput_rps=float(r["request_throughput_rps"]),
                    p99_ttft_ms=lat["p99_ttft_ms"], p99_tbt_ms=lat["p99_itl_ms"],
                    energy_per_token_j=float(r["energy_per_token_j"]),
                ))
    runs = pd.DataFrame(rows)
    assert len(runs) == 144, len(runs)
    assert (runs.completed == 250).all() and (runs.failed == 0).all()
    assert runs.groupby(["gpu", "model", "dataset", "chunk"]).size().eq(3).all()
    return runs


def pareto(xs, ys):
    """Indices of points not dominated by any other (lower x and lower y are better), sorted by x."""
    pts = list(zip(xs, ys))
    keep = [i for i, (x, y) in enumerate(pts)
            if not any(a <= x and b <= y and (a, b) != (x, y) for a, b in pts)]
    return sorted(keep, key=lambda i: pts[i][0])


def style_axes(ax):
    ax.grid(False)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def log_ticks(ax):
    # plain-number ticks at 1-2-3-5 steps (e.g. 30, 50, 100, 200 ms), no minor labels
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def grid(mean, lo, hi, gpus=("H100", "A100"), fname="final_grid", title=None,
         y="energy_per_token_j", ylabel="Energy per token (J)"):
    fig, axes = plt.subplots(len(ROWS), len(COLUMNS), figsize=(4.2 * len(COLUMNS), 3.3 * len(ROWS)),
                             sharey="row", constrained_layout=True)
    for r, (model, ds) in enumerate(ROWS):
        for c, (x, xlabel, logx, frontier) in enumerate(COLUMNS):
            ax = axes[r, c]
            allx = [mean.loc[(gpu, model, ds, ch), x] for gpu in gpus for ch in CHUNKS]
            slo = SLO.get(x)
            span = allx + ([slo[0]] if slo else [])          # the axis must reach the SLO line
            logx = logx and max(span) / min(span) >= 3

            for gpu in gpus:
                edge, ls = GPU_STYLE[gpu]
                xs, ys = [], []
                for ch in CHUNKS:
                    mx, my = mean.loc[(gpu, model, ds, ch), x], mean.loc[(gpu, model, ds, ch), y]
                    xs.append(mx); ys.append(my)
                    col = CHUNK_COLOR[ch]
                    ax.plot(mx, my, "o", ms=8, mfc=col, mec=edge, mew=1.2, zorder=3)
                if frontier:
                    f = pareto(xs, ys)
                    if len(f) == 1:   # one setting beats all others on both axes: halo it instead of a line
                        ax.plot(xs[f[0]], ys[f[0]], "o", ms=20, mfc=CHUNK_COLOR[CHUNKS[f[0]]], mec="none",
                                alpha=0.3, zorder=2.8)
                    ax.plot([xs[i] for i in f], [ys[i] for i in f], ls, color=INK2, lw=1.2, zorder=1)
                if x == "request_throughput_rps":   # offered request rate this GPU ran at
                    rate = mean.loc[(gpu, model, ds, "2048"), "request_rate"]
                    ax.axvline(rate, color=INK2, lw=1.8, ls="-", zorder=0)
                    ax.annotate(f"{gpu} rate {rate:.3g}", (rate, 1), xycoords=("data", "axes fraction"),
                                xytext=(3, -3), textcoords="offset points", va="top", fontsize=7, color=INK2)
            if x == "request_throughput_rps" and len(gpus) == 1:
                # +-10% around the rate (real differences are < 3%, don't magnify them), widened to fit every point
                d = 0.02 * rate
                ax.set_xlim(min(rate * 0.9, min(allx) - d), max(rate * 1.1, max(allx) + d))

            if slo:
                v, label = slo
                lo_x, hi_x = min(span), max(span)
                pad = (hi_x / lo_x) ** 0.06 if logx else None
                if logx:
                    ax.set_xlim(lo_x / pad, hi_x * pad)
                else:
                    d = 0.06 * (hi_x - lo_x)
                    ax.set_xlim(lo_x - d, hi_x + d)
                ax.axvline(v, color=SLO_COLOR, lw=1.8, ls="-", zorder=2)
                ax.annotate(label, (v, 0.5), xycoords=("data", "axes fraction"), xytext=(-3, 0),
                            textcoords="offset points", rotation=90, ha="right", va="center",
                            fontsize=7.5, color=INK, zorder=2.5,   # below the markers, so it never hides a point
                            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))

            ax.set_ymargin(0.08)   # keep markers at the extremes fully inside the panel
            if logx:
                log_ticks(ax)
            style_axes(ax)
            if r == len(ROWS) - 1:
                ax.set_xlabel(xlabel, color=INK2)
            if c == 0:
                ax.set_ylabel(f"{MODELS[model]} · {DATASETS[ds]}\n{ylabel}", color=INK2)
            if r == 0:
                ax.set_title(xlabel, color=INK, fontsize=10)

    handles = [Line2D([], [], marker="o", ls="", ms=8, mfc=CHUNK_COLOR[ch], mec="white", label=CHUNK_LABEL[ch])
               for ch in CHUNKS]
    gpu_handle = {"H100": Line2D([], [], marker="o", ls="-", color=INK2, ms=8, mfc=INK2, mec="white",
                                label=GPU_NAME["H100"]),
                  "A100": Line2D([], [], marker="o", ls="--", color=INK2, ms=8, mfc=INK2, mec="white",
                                label=GPU_NAME["A100"])}
    if len(gpus) == 1:   # the title names the GPU; SLO lines are labelled on the plot
        handles.append(Line2D([], [], ls=GPU_STYLE[gpus[0]][1], lw=1.2, color=INK2, label="Pareto frontier"))
        handles.append(Line2D([], [], marker="o", ls="", ms=20, mfc=INK2, mec="none", alpha=0.3,
                              label="single-point Pareto frontier"))
    else:                # both GPUs: the entries are the key to solid vs dashed frontier
        handles += [gpu_handle[g] for g in gpus]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, labelcolor=INK2)
    if title:
        fig.suptitle(title, color=INK, fontsize=13)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{fname}.{ext}"), dpi=150 if ext == "png" else None)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    runs = load_runs()
    g = runs.groupby(["gpu", "model", "dataset", "chunk"])[
        ["request_rate", "request_throughput_rps", "p99_ttft_ms", "p99_tbt_ms", "energy_per_token_j"]]
    mean, lo, hi = g.mean(), g.min(), g.max()
    for gpu in ("H100", "A100"):
        grid(mean, lo, hi, gpus=(gpu,), fname=f"final_grid_{gpu}", title=GPU_NAME[gpu])
    print(f"wrote final_grid_H100, final_grid_A100 (.png/.pdf) to {OUT_DIR}")


if __name__ == "__main__":
    main()
