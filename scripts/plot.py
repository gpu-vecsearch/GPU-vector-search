"""Plot benchmark, roofline, scaling and baseline results.

Figures (PNG, written to results/plots/; a figure whose input is missing is skipped,
and any old copy of it is deleted so stale plots never outlive their data):

  throughput.png  queries/s vs query batch size for every version and FAISS
                  (results/benchmark.csv, rows with the chosen k)
  roofline.png    each profiled kernel against the roof from the same Nsight
                  Compute run (results/roofline.csv), plus measured ceilings from
                  results/micro.csv when present
  scaling.png     v2 OpenMP speedup vs threads, from benchmark.csv rows labelled
                  v2-t<threads>  (bench_v2 --version v2-t8 with OMP_NUM_THREADS=8)
  gemm.png        cuBLAS GEMM GFLOP/s vs batch, FP32 and FP16 (results/cublas_gemm.csv)
  v4_variants.png queries/s vs batch for v3 and the three v4 distance kernels
                  (v4-simple, v4-4x4, v4) from benchmark.csv

When the same (label, batch, k) appears more than once in a CSV, the last row wins,
so re-running a benchmark replaces its point.

Needs matplotlib: scripts/setup_faiss.sh installs it into the FAISS venv
($HOME/.venvs/vecsearch-faiss), or pip install matplotlib anywhere.

Usage: python3 scripts/plot.py [--results results] [--out results/plots] [--k 10]
                               [--scaling-batch B]
"""

import argparse
import csv
import math
import os
import re
import sys

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
except ImportError:
    sys.exit("matplotlib is not installed; run: bash scripts/setup_faiss.sh "
             "(then use $HOME/.venvs/vecsearch-faiss/bin/python)")

# ---------------------------------------------------------------------------
# Palette and chrome (validated categorical palette, light mode, fixed order).
# ---------------------------------------------------------------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Color follows the entity, never its rank: each label owns one slot in every figure.
ENTITIES = [
    ("v1", "v1 serial CPU"),
    ("v2", "v2 OpenMP CPU"),
    ("v3", "v3 naive CUDA"),
    ("v4", "v4 tiled CUDA"),
    ("v5", "v5 fused top-k"),
    ("v6", "v6 WMMA FP16 (unfused)"),
    ("faiss-gpu-resident", "FAISS GPU (resident)"),
    ("faiss-gpu-e2e", "FAISS GPU (end-to-end)"),
]
SLOT = {label: i for i, (label, _) in enumerate(ENTITIES)}
NAME = dict(ENTITIES)

# Builds that share a version's palette slot: same color as the base version,
# told apart by line style and marker. label -> (base label, display name, marker).
# When a sibling is plotted, its base version is drawn dashed.
SIBLINGS = {
    "v6f": ("v6", "v6f WMMA FP16 + fused top-k", "D"),
}
# Builds kept in the CSVs but left out of the shared figures (see docs/report.md).
NOT_PLOTTED = {"v6q"}

# Earlier v4 distance kernels kept for comparison: no palette slot of their own,
# so they are drawn in recessive ink and told apart by dash and marker.
# label -> (display name, color, line style, marker)
VARIANTS = {
    "v4-simple": ("v4 simple tiling", MUTED, ":", "s"),
    "v4-4x4": ("v4 4x4 register tile", INK_2, "--", "^"),
}

KERNEL_NAMES = {
    "l2_naive_kernel": "distance",
    "topk_rows_kernel": "top-k",
    "dist_regtile_kernel": "distance",
    "dist_regtile8_kernel": "distance",
    "dist_tiled_kernel": "distance",
    "row_norms_kernel": "norms",
    "dist_wmma_kernel": "WMMA distance",
    "fused_topk_kernel": "fused WMMA + top-k",
}
# Small setup kernels (a few % of a version's time) left off the roofline so
# their labels don't crowd the kernels the comparison is about.
SETUP_KERNELS = {"row_norms_kernel", "v5_norms_kernel", "to_half_padded_kernel",
                 "gather_kernel"}


def style(fig, ax, title, subtitle):
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=10, width=1, length=4)
    ax.tick_params(which="minor", length=0)
    ax.grid(True, which="major", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.01, 0.925, subtitle, ha="left", va="top", fontsize=10, color=INK_2)


def label_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10.5)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10.5)


def compact(v, _pos=None):
    """1, 10, 100, 1K, 10K, 1M - one style per axis."""
    if v <= 0:
        return "0"
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= div:
            x = v / div
            return ("%.0f%s" if x >= 10 or x == int(x) else "%.1f%s") % (x, suffix)
    if v >= 1:
        return "%.0f" % v
    return ("%.2f" % v).rstrip("0").rstrip(".")


def flops_text(gflops):
    return "%.1f TFLOP/s" % (gflops / 1e3) if gflops >= 1e3 else "%.0f GFLOP/s" % gflops


def log_axis(axis, lo=None, hi=None):
    """Log axis with compact labels; adds 2x and 5x ticks when it spans < ~2.5 decades."""
    subs = (1.0,)
    if lo and hi and hi / lo < 10 ** 2.5:
        subs = (1.0, 2.0, 5.0)
    axis.set_major_locator(LogLocator(base=10, subs=subs))
    axis.set_minor_formatter(NullFormatter())
    axis.set_major_formatter(FuncFormatter(compact))


def label_along(ax, p0, p1, text, at, color, fontsize=9.5, offset=7):
    """Place text parallel to the segment p0-p1 (data coords), just above point `at`."""
    (x0, y0), (x1, y1) = ax.transData.transform([p0, p1])
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    ax.annotate(text, at, xytext=(-offset * math.sin(math.radians(angle)),
                                  offset * math.cos(math.radians(angle))),
                textcoords="offset points", rotation=angle, rotation_mode="anchor",
                ha="left", va="bottom", fontsize=fontsize, color=color)


def legend(ax, handles, outside=False, loc="upper left"):
    kw = dict(handles=handles, frameon=False, fontsize=9.5, labelcolor=INK_2, handlelength=1.4,
              borderaxespad=0.2)
    if outside:
        return ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), **kw)
    return ax.legend(loc=loc, **kw)


def save(fig, path):
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path)


def read_csv(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def line_with_markers(ax, xs, ys, color, label, linestyle="-", marker="o"):
    (h,) = ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round",
                   linestyle=linestyle, marker=marker, markersize=8, markerfacecolor=color, markeredgecolor=SURFACE,
                   markeredgewidth=2, label=label, zorder=3)
    return h


def end_labels(fig, ax, series, min_gap_pt=13):
    """Direct labels at line ends (only for <= 4 series), in text ink. If any two ends
    are closer than a label's height, skip them all: the legend carries identity, and
    nudged labels would detach from their lines."""
    ends = sorted(ax.transData.transform((xs[-1], ys[-1]))[1] for xs, ys, _ in series)
    min_gap = min_gap_pt * fig.dpi / 72.0
    if any(b - a < min_gap for a, b in zip(ends, ends[1:])):
        return False
    for xs, ys, text in series:
        ax.annotate(text, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9.5, color=INK)
    return True


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_throughput(rows, k, out):
    points = {}
    for r in rows:
        if int(r["k"]) != k:
            continue
        label = r["version"]
        if label not in SLOT and label not in SIBLINGS:
            continue  # scaling rows (v2-t8) and unknown labels are not plotted here
        points.setdefault(label, {})[int(r["batch"])] = float(r["throughput_qps"])
    unknown = sorted({r["version"] for r in rows} - set(SLOT) - set(SIBLINGS) - NOT_PLOTTED -
                     {r["version"] for r in rows if re.match(r"^v2-t\d+$", r["version"])})
    if unknown:
        print("throughput: ignoring unknown labels %s (add them to ENTITIES)" % ", ".join(unknown))
    if not points:
        print("throughput: no rows with k=%d in benchmark.csv, skipped" % k)
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.subplots_adjust(top=0.84)
    style(fig, ax, "Throughput vs. query batch size",
          "SIFT1M (1M x 128), exact top-%d, median of timed runs. GPU versions copy the database to "
          "the device on every call; FAISS (resident) keeps it there." % k)
    handles, ends = [], []
    plotted_bases = {SIBLINGS[s][0] for s in SIBLINGS if s in points}
    order = []
    for label, _ in ENTITIES:
        order.append((label, NAME[label], label, "o"))
        order += [(s, name, base, m) for s, (base, name, m) in SIBLINGS.items() if base == label]
    for label, name, base, marker in order:
        if label not in points:
            continue
        xs = sorted(points[label])
        ys = [points[label][x] for x in xs]
        dashed = label in plotted_bases
        handles.append(line_with_markers(ax, xs, ys, SERIES[SLOT[base]], name,
                                         "--" if dashed else "-", marker))
        ends.append((xs, ys, name))
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_axis(ax.xaxis)
    log_axis(ax.yaxis)
    ally = [y for _, ys, _ in ends for y in ys]
    log_axis(ax.yaxis, min(ally), max(ally))
    label_axes(ax, "Queries per batch", "Queries per second")
    if len(handles) >= 2:
        legend(ax, handles, outside=len(handles) > 4)
    if len(handles) <= 4:
        right = ax.get_xlim()[1]
        ax.set_xlim(right=max(max(xs) for xs, _, _ in ends) * 4)
        if not end_labels(fig, ax, ends):
            ax.set_xlim(right=right)
    save(fig, os.path.join(out, "throughput.png"))


def place_point_labels(fig, ax, labels, extra=()):
    """Direct-label every point (identity never rests on color alone), trying a few
    positions per label and keeping the first that overlaps no earlier text."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig.canvas.draw()  # labels and transforms must be laid out before measuring
    renderer = fig.canvas.get_renderer()
    taken = [Text.get_window_extent(t, renderer) for t in ax.texts] + list(extra)
    inside = ax.get_window_extent(renderer)
    slack = 30 * fig.dpi / 72.0  # a label may run a little past the right edge of the plot
    pad = 9 * fig.dpi / 72.0  # roughly a marker's radius plus its ring, in pixels
    # Points closer than a marker's radius (v4 and v6 distance kernels) get one
    # combined label at the upper point: separate labels would need leader lines.
    groups = []
    for (x, y), text in sorted(labels, key=lambda item: -item[0][1]):
        cx, cy = ax.transData.transform((x, y))
        for g in groups:
            if math.hypot(cx - g["cx"], cy - g["cy"]) < pad:
                g["text"] += "\n" + text
                g["points"].append((x, y))
                break
        else:
            groups.append(dict(cx=cx, cy=cy, xy=(x, y), text=text, points=[(x, y)]))
    merged = [(g["xy"], g["text"]) for g in groups]
    own = {}  # point -> its marker box, which its own leader line may enter
    for (x, y), _ in labels:
        cx, cy = ax.transData.transform((x, y))
        own[(x, y)] = Bbox([[cx - pad, cy - pad], [cx + pad, cy + pad]])
        taken.append(own[(x, y)])
    leaders = []  # sample points (pixels) along every placed leader line

    def leader_points(box, cx, cy, n=48):
        # matplotlib aims the line from the center of the label box at the marker;
        # keep only the part outside the label box.
        sx, sy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        pts = [(sx + (cx - sx) * i / n, sy + (cy - sy) * i / n) for i in range(n + 1)]
        return [(px, py) for px, py in pts if not (box.x0 <= px <= box.x1 and box.y0 <= py <= box.y1)]

    def hits(points, b):
        return any(b.x0 <= px <= b.x1 and b.y0 <= py <= b.y1 for px, py in points)
    # Points sit under the roof, so try spots below a point before spots above it.
    candidates = [((10, -2), "left", "top"), ((-10, -2), "right", "top"),
                  ((10, -32), "left", "top"), ((-10, -32), "right", "top"),
                  ((10, -62), "left", "top"), ((-10, -62), "right", "top"),
                  ((10, 4), "left", "bottom"), ((-10, 4), "right", "bottom")]
    far = [((-10, 34), "right", "bottom"), ((10, 34), "left", "bottom"),
           ((-40, 4), "right", "bottom"), ((-40, -2), "right", "top")]
    # Bottom-up order gave the fewest collisions with the current set of points.
    for (x, y), text in sorted(merged, key=lambda item: item[0][1]):
        placed, best = None, None
        # Farther spots (with a leader line) are tried only after every near spot failed.
        for offset, ha, va in candidates + far:
            # A label set away from its point gets a thin leader line back to it.
            leader = dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=2, shrinkB=6) \
                if abs(offset[1]) > 20 else None
            t = ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va,
                            fontsize=9, color=INK, linespacing=1.3, arrowprops=leader, zorder=3.5,
                            bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))
            t.update_positions(renderer)  # resolve offset coordinates before measuring the text
            box = Text.get_window_extent(t, renderer)  # the text alone, not its leader line
            fits = box.x1 <= inside.x1 + slack and box.x0 >= inside.x0
            cx, cy = ax.transData.transform((x, y))
            line = leader_points(box, cx, cy) if leader else []
            # Free means: the text overlaps no earlier text or marker, no earlier
            # leader line crosses the text, and its own leader crosses no text.
            clear = (not any(box.overlaps(b) for b in taken)
                     and not any(hits(pts, box) for pts in leaders)
                     and not any(hits(line, b) for b in taken if not any(b is m for m in own.values())))
            if fits and clear:
                placed = box
                if line:
                    leaders.append(line)
                break
            t.remove()
            # Remember the spot with the least overlap (inside the axes first) as a fallback.
            def area(o):
                w = min(box.x1, o.x1) - max(box.x0, o.x0)
                h = min(box.y1, o.y1) - max(box.y0, o.y0)
                return w * h if w > 0 and h > 0 else 0
            cost = (not fits, sum(area(o) for o in taken))
            if (best is None or cost < best[0]) and (offset, ha, va) in candidates:
                best = (cost, offset, ha, va, leader)
        if placed is None:  # nothing free: use the spot with the least overlap
            if os.environ.get("PLOT_DEBUG"):
                print("label fallback:", text.split("\n")[0])
            _, offset, ha, va, leader = best
            t = ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va,
                            fontsize=9, color=INK, linespacing=1.3, arrowprops=leader, zorder=3.5,
                            bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))
            t.update_positions(renderer)
            placed = Text.get_window_extent(t, renderer)
        taken.append(placed)


def kernel_label(version, kernel):
    base = re.sub(r"<.*>$", "", kernel)
    if version == "v5" and base == "fused_chunks":
        return "v5 direct baseline"
    if version == "v5" and base == "v5_tiled_chunks":
        return "v5 tiled + fused top-k"
    if version == "v5" and base == "v5_norms_kernel":
        return "v5 norms"
    return "%s %s" % (version, KERNEL_NAMES.get(base, re.sub(r"_kernel$", "", base)))


def plot_roofline(rows, micro, out):
    setup = [r for r in rows if re.sub(r"<.*>$", "", r["kernel"]) in SETUP_KERNELS]
    if setup:
        print("roofline: setup kernels not plotted: %s"
              % ", ".join(kernel_label(r["version"], r["kernel"]) for r in setup))
    rows = [r for r in rows if r not in setup]
    skipped_builds = sorted({r["version"] for r in rows if r["version"] in NOT_PLOTTED})
    if skipped_builds:
        print("roofline: builds not plotted: %s" % ", ".join(skipped_builds))
    rows = [r for r in rows if r["version"] not in NOT_PLOTTED]

    # One profile per version: the largest batch (profile names look like
    # v4_b1000_k10). Small-batch profiles answer other questions, and their
    # padded tiles would sit on the roofline as misleading extra points.
    def batch_of(r):
        m = re.search(r"_b(\d+)_", r["profile"])
        return int(m.group(1)) if m else 0
    largest = {}
    for r in rows:
        largest[r["version"]] = max(largest.get(r["version"], 0), batch_of(r))
    other = sorted({r["profile"] for r in rows if batch_of(r) != largest[r["version"]]})
    if other:
        print("roofline: only the largest-batch profile per version is plotted; skipped %s"
              % ", ".join(other))
    rows = [r for r in rows if batch_of(r) == largest[r["version"]]]

    pts = [r for r in rows if float(r["gflop"]) > 0 and float(r["achieved_gflops"]) > 0]
    skipped = [kernel_label(r["version"], r["kernel"]) for r in rows if r not in pts]
    if not pts:
        print("roofline: no kernels with FP32 or Tensor Core work in roofline.csv, skipped")
        return
    if skipped:
        print("roofline: not plotted (no FLOPs, e.g. top-k compares only): %s" % ", ".join(skipped))

    # Kernels on the FP32 pipe share the FP32 roof; kernels that issue Tensor Core
    # (HMMA) instructions are measured against a second, higher Tensor Core roof.
    # Rows from before roofline.py knew about Tensor Cores have no compute_pipe.
    def pipe(r):
        return r.get("compute_pipe") or "fp32"
    fp32_rows = [r for r in pts if pipe(r) == "fp32"]
    tensor_rows = [r for r in pts if pipe(r) == "tensor"]
    ref = (fp32_rows or pts)[0]
    peak = float(ref["peak_gflops"]) if fp32_rows else 0.0
    tpeak = float(tensor_rows[0]["peak_gflops"]) if tensor_rows else 0.0
    bw = float(ref["peak_dram_gbs"])
    top = max(peak, tpeak)
    ais = [float(r["ai_flop_per_byte"]) for r in pts]
    xmin = 10 ** math.floor(math.log10(min(ais + [0.1]) / 2))
    xmax = 10 ** math.ceil(math.log10(max(ais + [top / bw]) * 20))
    xs = [xmin * (xmax / xmin) ** (i / 200.0) for i in range(201)]

    fig, ax = plt.subplots(figsize=(8, 5.2))
    fig.subplots_adjust(top=0.85)
    style(fig, ax, "Roofline: where each kernel sits",
          "Achieved GFLOP/s (FP32 or Tensor Core) vs. arithmetic intensity (DRAM). Roofs and "
          "points from Nsight Compute, at profiling clocks%s.\n\"%% of roof\" in each label is against the Nsight "
          "Compute roof; the thin grey lines are our measured ceilings (boost clocks)." % (", " + ref["device"].replace("NVIDIA ", "")
                                                                  if ref.get("device") else ""))
    if peak:
        ax.plot(xs, [min(peak, x * bw) for x in xs], color=INK_2, linewidth=1.5, zorder=2)
    if tpeak:
        ax.plot(xs, [min(tpeak, x * bw) for x in xs], color=INK_2, linewidth=1.5, linestyle="--",
                zorder=2)
    ridge = (peak or tpeak) / bw

    # Measured ceilings (boost clocks) from the microbenchmarks, only if they were
    # measured on the same GPU model as the profile (Euler mixes GPU models).
    device = ref.get("device", "")
    latest = {}
    for r in micro:
        if device and r.get("device", "") != device:
            continue
        latest[r["test"]] = float(r["value"])
    other = sorted({r.get("device", "") for r in micro} - {device}) if device else []
    if micro and not latest:
        print("roofline: measured ceilings not drawn: micro.csv is from %s, the profile from %s"
              % (", ".join(other) or "an unknown GPU", device or "an unknown GPU"))
    m_bw = max([latest[t] for t in ("dram_read", "dram_copy") if t in latest] or [0])
    m_fl = latest.get("fp32_fma", 0)
    if m_bw and m_fl:
        ax.plot(xs, [min(m_fl, x * m_bw) for x in xs], color=MUTED, linewidth=1, zorder=1)
    m_tc = latest.get("fp16_wmma_fp32acc", 0) if tensor_rows else 0
    if m_bw and m_tc:
        ax.plot(xs, [min(m_tc, x * m_bw) for x in xs], color=MUTED, linewidth=1, linestyle="--",
                zorder=1)

    handles, seen, labels = [], set(), []
    for r in pts:
        v = r["version"]
        if v in SIBLINGS:
            color, marker = SERIES[SLOT[SIBLINGS[v][0]]], SIBLINGS[v][2]
        else:
            color = SERIES[SLOT[v]] if v in SLOT else VARIANTS.get(v, (v, INK_2))[1]
            marker = VARIANTS[v][3] if v in VARIANTS else "o"
        x, y = float(r["ai_flop_per_byte"]), float(r["achieved_gflops"])
        display_name = "v5 direct baseline" if v == "v5" and r["kernel"] == "fused_chunks" else \
            SIBLINGS[v][1] if v in SIBLINGS else NAME.get(v, VARIANTS.get(v, (v,))[0])
        h = ax.scatter([x], [y], s=90, color=color, marker=marker, edgecolors=SURFACE, linewidths=2,
                       zorder=4, label=display_name)
        if display_name not in seen:
            handles.append(h)
            seen.add(display_name)
        labels.append(((x, y), "%s\n%.0f GFLOP/s, %.0f%% of roof"
                       % (kernel_label(v, r["kernel"]), y, float(r["pct_of_roof"]))))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xmin, xmax)
    lows = [float(r["achieved_gflops"]) for r in pts]
    ax.set_ylim(10 ** math.floor(math.log10(min(lows + [xmin * bw]) / 3)), top * 4)
    log_axis(ax.xaxis)
    log_axis(ax.yaxis)
    label_axes(ax, "Arithmetic intensity (FLOP per DRAM byte)", "GFLOP/s")
    x_lab = xmin * 2
    label_along(ax, (xmin, xmin * bw), (ridge, peak or tpeak), "DRAM %.0f GB/s" % bw,
                (x_lab, x_lab * bw), INK_2)
    # Ceiling labels live in the right margin, beside the line ends, where no data can be.
    # The profiled roof's label hangs below its line; the measured one sits above its own.
    # The two FP32 lines and the two Tensor Core lines are close together, so each pair
    # gets one-line labels on opposite sides: the upper line's label above it, the
    # lower line's label below it.
    def margin(text, y, above, color, size):
        ax.annotate(text, (xmax, y), xytext=(16, 2 if above else -2), textcoords="offset points",
                    fontsize=size, color=color, ha="left", va="bottom" if above else "top",
                    annotation_clip=False)
    fp32_pair = [(peak, "FP32 peak %s, ridge %.0f FLOP/byte" % (flops_text(peak), peak / bw),
                  INK_2, 9.5)] if peak else []
    if m_bw and m_fl:
        fp32_pair.append((m_fl, "measured FP32 (boost clocks) %s, %.0f GB/s" % (flops_text(m_fl), m_bw),
                          MUTED, 8.5))
    tc_pair = [(tpeak, "Tensor Core peak %s, ridge %.0f FLOP/byte" % (flops_text(tpeak), tpeak / bw),
                INK_2, 9.5)] if tpeak else []
    if m_bw and m_tc:
        tc_pair.append((m_tc, "measured Tensor Core (boost clocks) %s" % flops_text(m_tc), MUTED, 8.5))
    for pair in (fp32_pair, tc_pair):
        pair.sort(key=lambda item: -item[0])
        for i, (y, text, color, size) in enumerate(pair):
            margin(text, y, i == 0, color, size)
    # The legend goes in first so that the point labels can avoid it.
    extra = []
    if len(handles) >= 2:
        leg = legend(ax, handles, loc="lower right")
        fig.canvas.draw()
        extra.append(leg.get_window_extent(fig.canvas.get_renderer()))
    place_point_labels(fig, ax, labels, extra)
    save(fig, os.path.join(out, "roofline.png"))


def plot_scaling(rows, k, batch, out):
    by_t = {}
    for r in rows:
        m = re.match(r"^v2-t(\d+)$", r["version"])
        if m and int(r["k"]) == k:
            by_t.setdefault(int(r["batch"]), {})[int(m.group(1))] = float(r["latency_ms"])
    if not by_t:
        print("scaling: no v2-t<threads> rows in benchmark.csv, skipped "
              "(run bench_v2 --version v2-t<N> with OMP_NUM_THREADS=<N>)")
        return
    if batch is None:
        batch = max(by_t, key=lambda b: (len(by_t[b]), b))
    if batch not in by_t:
        print("scaling: no v2-t rows at batch %d, skipped" % batch)
        return
    lat = by_t[batch]
    threads = sorted(lat)
    t0 = threads[0]
    speedup = [lat[t0] / lat[t] * t0 for t in threads]  # relative to 1 thread (scaled if t0 > 1)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    fig.subplots_adjust(top=0.84)
    style(fig, ax, "v2 OpenMP speedup vs. threads",
          "SIFT1M, batch %d, top-%d; speedup over %d thread%s." % (batch, k, t0, "" if t0 == 1 else "s")
          + ("" if t0 == 1 else " (scaled to 1-thread units)"))
    ax.plot(threads, threads, color=MUTED, linewidth=1, zorder=2)
    ax.annotate("ideal", (threads[-1], threads[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9.5, color=MUTED)
    line_with_markers(ax, threads, speedup, SERIES[SLOT["v2"]], NAME["v2"])
    ax.annotate("%.1fx at %d threads" % (speedup[-1], threads[-1]), (threads[-1], speedup[-1]),
                xytext=(6, -12), textcoords="offset points", va="center", fontsize=9.5, color=INK)
    ax.set_xlim(0, threads[-1] * 1.15)
    ax.set_ylim(0, max(threads[-1], max(speedup)) * 1.1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 4, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 4, 5, 10]))
    label_axes(ax, "OpenMP threads", "Speedup")
    save(fig, os.path.join(out, "scaling.png"))


def plot_gemm(rows, out):
    pts = {}
    for r in rows:
        pts.setdefault(r["precision"], {})[int(r["batch"])] = float(r["gflops"])
    if not pts:
        print("gemm: no results/cublas_gemm.csv rows, skipped")
        return
    names = {"fp32": "cuBLAS FP32 (SGEMM)", "fp16": "cuBLAS FP16, FP32 accumulate (Tensor Cores)"}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.subplots_adjust(top=0.84)
    style(fig, ax, "cuBLAS GEMM throughput vs. batch size",
          "C = Q x X^T with X = 1M x 128 (the distance GEMM). Kernel time only; no transfers or top-k.")
    handles, ends = [], []
    for i, prec in enumerate(p for p in ("fp32", "fp16") if p in pts):
        xs = sorted(pts[prec])
        ys = [pts[prec][x] for x in xs]
        handles.append(line_with_markers(ax, xs, ys, SERIES[i], names[prec]))
        ends.append((xs, ys, prec.upper()))
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_axis(ax.xaxis)
    ally = [y for _, ys, _ in ends for y in ys]
    log_axis(ax.yaxis, min(ally), max(ally))
    label_axes(ax, "Queries per batch (B)", "GFLOP/s")
    if len(handles) >= 2:
        legend(ax, handles)
    right = ax.get_xlim()[1]
    ax.set_xlim(right=max(max(xs) for xs, _, _ in ends) * 4)
    if not end_labels(fig, ax, ends):
        ax.set_xlim(right=right)
    save(fig, os.path.join(out, "gemm.png"))


def plot_v4_variants(rows, k, out):
    """Throughput of the three v4 distance kernels, with v3 as the starting point.
    v3 and v4 keep their colors from every other figure; the earlier v4 kernels are
    drawn in recessive ink with their own dash and marker, and every line is labelled."""
    series = [("v3", "v3 naive", SERIES[SLOT["v3"]], "-", "o")]
    series += [(label,) + VARIANTS[label] for label in ("v4-simple", "v4-4x4")]
    series += [("v4", "v4 8x8, float4, double buffer", SERIES[SLOT["v4"]], "-", "o")]
    points = {}
    for r in rows:
        if int(r["k"]) == k and r["version"] in {s[0] for s in series}:
            points.setdefault(r["version"], {})[int(r["batch"])] = float(r["throughput_qps"])
    if sum(1 for s in series if s[0] in points) < 2:
        print("v4_variants: fewer than two of v3/v4-simple/v4-4x4/v4 in benchmark.csv, skipped")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.subplots_adjust(top=0.84)
    style(fig, ax, "v4 distance kernels: throughput vs. query batch size",
          "SIFT1M (1M x 128), exact top-%d, median of timed runs, database copied to the device "
          "on every call." % k)
    handles, ends = [], []
    for label, name, color, dash, marker in series:
        if label not in points:
            continue
        xs = sorted(points[label])
        ys = [points[label][x] for x in xs]
        (h,) = ax.plot(xs, ys, color=color, linewidth=2, linestyle=dash, marker=marker,
                       markersize=8, markerfacecolor=color, markeredgecolor=SURFACE,
                       markeredgewidth=2, label=name, zorder=3)
        handles.append(h)
        ends.append((xs, ys, name))
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_axis(ax.xaxis)
    ally = [y for _, ys, _ in ends for y in ys]
    log_axis(ax.yaxis, min(ally), max(ally))
    label_axes(ax, "Queries per batch", "Queries per second")
    # Longer handles than legend() uses, so each line's dash pattern is visible.
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK_2,
              handlelength=3, borderaxespad=0.2)
    right = ax.get_xlim()[1]
    ax.set_xlim(right=max(max(xs) for xs, _, _ in ends) * 8)
    if not end_labels(fig, ax, ends):
        ax.set_xlim(right=right)
    save(fig, os.path.join(out, "v4_variants.png"))


FIGURES = ("throughput.png", "roofline.png", "scaling.png", "gemm.png", "v4_variants.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="default: <results>/plots")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--scaling-batch", type=int, default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.results, "plots")
    os.makedirs(out, exist_ok=True)
    for name in FIGURES:  # remove old figures; a skipped one must not linger from earlier data
        path = os.path.join(out, name)
        if os.path.exists(path):
            os.remove(path)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

    bench = read_csv(os.path.join(args.results, "benchmark.csv"))
    plot_throughput(bench, args.k, out)
    plot_roofline(read_csv(os.path.join(args.results, "roofline.csv")),
                  read_csv(os.path.join(args.results, "micro.csv")), out)
    plot_scaling(bench, args.k, args.scaling_batch, out)
    plot_gemm(read_csv(os.path.join(args.results, "cublas_gemm.csv")), out)
    plot_v4_variants(bench, args.k, out)


if __name__ == "__main__":
    main()
