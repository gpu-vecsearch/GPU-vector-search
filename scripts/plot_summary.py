"""Summary chart for the final presentation (slide 18): throughput of every
version at 10,000 queries, k = 10, on SIFT1M, styled to match the deck's other
charts (same per-version colors as the throughput and roofline plots).

Reads results/benchmark.csv (GPU versions and FAISS, median of 5 calls) and the
CPU result files in results/cpu/ (median of their runs), and writes
results/plots/summary_throughput.png.

Usage: python3 scripts/plot_summary.py
"""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "plots" / "summary_throughput.png"

BATCH, K = 10000, 10

# Deck colors: navy title bar for the CPU versions; the GPU colors are the ones
# used for each version in the deck's throughput and roofline charts.
NAVY = "#1f4e79"
COLORS = {
    "cpu": NAVY,
    "v3": "#2aa57c",
    "v4-simple": "#8c8c8c",
    "v4-4x4": "#4a4a4a",
    "v4": "#e8a317",
    "v5": "#e07ba8",
}
FAISS_E2E, FAISS_RES = "#e04b4b", "#6a5acd"
PLOT_BG, GRID, TEXT, TEXT_2 = "#fafaf8", "#e4e4e0", "#222222", "#6b6b6b"

# (tick label, source file, version name in that file, color key)
BARS = [
    ("v1\nserial", "cpu/serial_k10_138340.csv", "v1", "cpu"),
    ("v1.1\nSIMD", "cpu/simd_k10.csv", "v1.1", "cpu"),
    ("v1.2\nblocked", "cpu/blocked_q32_b32.csv", "v1.2", "cpu"),
    ("v2\nOpenMP", "cpu/omp_t48.csv", "v2", "cpu"),
    ("v3\nnaive", "benchmark.csv", "v3", "v3"),
    ("v4\nsimple", "benchmark.csv", "v4-simple", "v4-simple"),
    ("v4\n4×4", "benchmark.csv", "v4-4x4", "v4-4x4"),
    ("v4\n8×8", "benchmark.csv", "v4", "v4"),
    ("v5\nfused", "benchmark.csv", "v5", "v5"),
]


def median_latency_ms(path, version):
    times = []
    with open(RESULTS / path, newline="") as f:
        for r in csv.DictReader(f):
            if r["version"] == version and int(r["batch"]) == BATCH and int(r["k"]) == K:
                times.append(float(r["latency_ms"]))
    if not times:
        raise SystemExit(f"no {version} row at batch {BATCH}, k {K} in {path}")
    return statistics.median(times)


def qps(ms):
    return BATCH / (ms / 1000.0)


def fmt(q):
    return f"{q:,.0f}" if q >= 100 else f"{q:.1f}"


def main():
    bars = [(label, COLORS[key], qps(median_latency_ms(path, v))) for label, path, v, key in BARS]
    faiss_e2e = qps(median_latency_ms("benchmark.csv", "faiss-gpu-e2e"))
    faiss_res = qps(median_latency_ms("benchmark.csv", "faiss-gpu-resident"))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    fig, ax = plt.subplots(figsize=(13.33, 6.0), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor(PLOT_BG)

    # Leave a gap between the CPU and GPU groups.
    xs = [i if i < 4 else i + 0.6 for i in range(len(bars))]

    for x, (label, color, q) in zip(xs, bars):
        ax.bar(x, q, width=0.62, bottom=1, color=color, zorder=3)
        # Value inside the top of the bar, so nothing collides with the FAISS line.
        ax.text(x, q / 1.35, fmt(q), ha="center", va="top", fontsize=12.5,
                fontweight="bold", color="white", zorder=4)

    # FAISS (same search() interface: copies the database every call) as one reference line.
    x0, x1 = xs[4] - 0.45, xs[-1] + 0.45
    ax.hlines(faiss_e2e, x0, x1, colors=FAISS_E2E, linestyles=(0, (5, 3)), linewidth=2, zorder=2)
    ax.text(x1 + 0.08, faiss_e2e, f"FAISS\n{fmt(faiss_e2e)}", color=FAISS_E2E, fontsize=12.5,
            fontweight="bold", va="center", ha="left")

    # Group captions.
    ax.text((xs[0] + xs[3]) / 2, 2.2e5, "CPU  (Euler node)", ha="center", fontsize=13,
            fontweight="bold", color=NAVY)
    ax.text((xs[4] + xs[-1]) / 2, 2.2e5, "GPU  (RTX 4000 Ada)", ha="center", fontsize=13,
            fontweight="bold", color=NAVY)

    # Call-out 1: the best CPU version beats the naive GPU.
    v2_q, v3_q = bars[3][2], bars[4][2]
    ax.hlines(v2_q, xs[3] + 0.31, xs[4] + 0.31, colors=NAVY, linestyles=(0, (2, 2)), linewidth=1.5, zorder=4)
    ax.text((xs[3] + xs[4]) / 2, v2_q * 1.35, f"v2 is {v2_q / v3_q:.1f}× v3",
            ha="center", va="bottom", fontsize=11.5, color=NAVY)

    # Call-out 2: the overall gain, in the empty space above the early CPU bars.
    v1_q, v5_q = bars[0][2], bars[-1][2]
    ax.text(xs[0] - 0.3, 9e3, f"{v5_q / v1_q:,.0f}×", ha="left", va="bottom",
            fontsize=30, fontweight="bold", color=NAVY)
    ax.text(xs[0] - 0.3, 6e3, "faster from v1 (serial)\nto v5 (fused GPU)", ha="left", va="top",
            fontsize=12, color=TEXT_2)

    ax.set_yscale("log")
    ax.set_ylim(1, 5e5)
    ticks = [1, 10, 100, 1e3, 1e4, 1e5]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["1", "10", "100", "1K", "10K", "100K"])
    ax.set_ylabel("Queries per second", color=TEXT_2)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 1.3)
    ax.tick_params(axis="x", length=0, colors=TEXT, pad=6)
    ax.tick_params(axis="y", colors=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")

    fig.text(0.01, 0.01,
             "SIFT1M, exact top-10, batch of 10,000 queries. GPU: median of 5 calls, database copied every call.\n"
             "CPU: median of 3 runs. FAISS GpuIndexFlatL2: 30,790 q/s with the database kept on the GPU.",
             fontsize=10, color=TEXT_2, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
