"""Check the two V5 sweeps, write speedups, optionally publish/plot final rows.

Run on a local machine, or inside an authorized Slurm compute job on Euler:
  python3 scripts/v5_compare.py --promote --plot
Inputs default to results/v5_serial/ and results/v5_warp/. Each directory must
contain its ten-case benchmark.csv and one job-*.txt (override logs via flags).
"""
import argparse
import csv
import math
import os
from pathlib import Path
import re


FIELDS = ["version", "batch", "k", "latency_ms", "throughput_qps", "recall_at_k"]
CASES = {(b, k) for k in (10, 100) for b in (1, 10, 100, 1000, 10000)}


def load_sweep(directory, label, log_path):
    with (directory / "benchmark.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    points = {(int(row["batch"]), int(row["k"])): row for row in rows}
    if len(rows) != 10 or set(points) != CASES or any(row["version"] != label for row in rows):
        raise ValueError(f"{directory}: expected one complete ten-case {label} sweep")
    if log_path is None:
        logs = list(directory.glob("job-*.txt"))
        if len(logs) != 1:
            raise ValueError(f"{directory}: specify the matching job log explicitly")
        log_path = logs[0]
    log = log_path.read_text()
    pattern = (r"\[" + re.escape(label) +
               r"\] N=1000000 d=128 batch=(\d+) k=(\d+)[^\n]*\n(.*?)" +
               r"(?=\n\[" + re.escape(label) + r"\]|\Z)")
    blocks = re.findall(pattern, log, re.S)
    if len(blocks) != 10 or {(int(b), int(k)) for b, k, _ in blocks} != CASES:
        raise ValueError(f"{log_path}: missing or duplicate SIFT1M run output")
    for batch, k, block in blocks:
        row = points[int(batch), int(k)]
        median = re.search(r"latency ms: median ([\d.]+)", block)
        result = re.search(r"throughput: ([\d.]+) queries/s\s+recall@\d+: ([\d.]+)", block)
        if median is None or result is None:
            raise ValueError(f"{log_path}: missing timing/recall for batch={batch}, k={k}")
        for field, logged in (("latency_ms", median[1]), ("throughput_qps", result[1]),
                              ("recall_at_k", result[2])):
            value = float(row[field])
            if not math.isfinite(value) or value != float(logged):
                raise ValueError(f"{log_path}: CSV/log mismatch for {field}, batch={batch}, k={k}")
        if float(row["latency_ms"]) <= 0 or float(row["throughput_qps"]) <= 0:
            raise ValueError("Timings and throughput must be positive")
        if not re.search(r"tie-aware recall@\d+: 1\.0000\s+\(misses \d+: \d+ tied with "
                         r"k-th true distance, 0 farther, 0 invalid/duplicate ids\)", block):
            raise ValueError(f"{log_path}: tie-aware correctness check failed")
    metadata = {}
    for name, expression in (
        ("job", r"^job=(\d+)"), ("commit", r"^commit=([0-9a-f]{40})$"),
        ("gpu", r"^NVIDIA RTX 4000 Ada Generation, GPU-[^\n]+$"),
        ("compiler", r"^Build cuda_[^\n]+$"),
        ("build", r"^nvcc [^\n]+(?:\n\t[^\n]+)?"),
    ):
        match = re.search(expression, log, re.M)
        if match is None:
            raise ValueError(f"{log_path}: missing {name} provenance")
        metadata[name] = match[1] if match.lastindex else match[0]
    if not re.search(r"\brepeat=5(?:\s|$)", log) or "nvcc -O3 -std=c++17 -lineinfo" not in log:
        raise ValueError(f"{log_path}: expected fresh optimized build and five timed calls")
    return points, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial-dir", type=Path, default=Path("results/v5_serial"))
    parser.add_argument("--warp-dir", type=Path, default=Path("results/v5_warp"))
    parser.add_argument("--serial-log", type=Path)
    parser.add_argument("--warp-log", type=Path)
    parser.add_argument("--promote", action="store_true", help="append official v5 rows to benchmark.csv")
    parser.add_argument("--plot", action="store_true", help="write speedup PNG with matplotlib")
    args = parser.parse_args()
    if args.promote:
        parser.error('This compares historical direct-distance baselines. Publish current V5 with scripts/v5_tiled_results.py --promote instead.')
    serial, before = load_sweep(args.serial_dir, "v5-serial", args.serial_log)
    warp, after = load_sweep(args.warp_dir, "v5-warp", args.warp_log)
    if any(before[field] != after[field] for field in ("gpu", "compiler", "build")):
        raise ValueError("Controlled comparison requires the same GPU UUID/driver, compiler and build flags")
    comparison = []
    for batch, k in sorted(CASES, key=lambda case: (case[1], case[0])):
        old, new = float(serial[batch, k]["latency_ms"]), float(warp[batch, k]["latency_ms"])
        comparison.append(dict(batch=batch, k=k, serial_latency_ms=f"{old:.3f}",
                               warp_latency_ms=f"{new:.3f}", speedup=f"{old / new:.6f}",
                               latency_reduction_pct=f"{100 * (1 - new / old):.6f}",
                               serial_job=before["job"], warp_job=after["job"]))
    output = Path("results/v5_comparison.csv")
    with output.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(comparison[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparison)
    print(f"Checked all ten cases on matching GPU/compiler; wrote {output}")
    for row in comparison:
        print(f"batch={row['batch']:5d} k={row['k']:3d} speedup={row['speedup']}x")

    if args.promote:
        official = Path("results/benchmark.csv")
        latest = {}
        if official.exists():
            with official.open(newline="") as source:
                for row in csv.DictReader(source):
                    latest[row["version"], int(row["batch"]), int(row["k"])] = row
        promoted = [dict(warp[b, k], version="v5") for b, k in
                    sorted(CASES, key=lambda case: (case[1], case[0]))]
        additions = [row for row in promoted if
                     latest.get(("v5", int(row["batch"]), int(row["k"]))) != row]
        if additions:
            empty = not official.exists() or official.stat().st_size == 0
            needs_newline = not empty and not official.read_bytes().endswith(b"\n")
            with official.open("a", newline="") as destination:
                if needs_newline:
                    destination.write("\n")
                writer = csv.DictWriter(destination, fieldnames=FIELDS, lineterminator="\n")
                if empty:
                    writer.writeheader()
                writer.writerows(additions)
        print(f"Appended {len(additions)} final v5 rows to {official}")

    if args.plot:
        cache = Path("build/matplotlib-cache")
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve()))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(figsize=(7.5, 4.5))
        for k, color in ((10, "#1b7f79"), (100, "#2855a1")):
            rows = [row for row in comparison if row["k"] == k]
            axes.plot([row["batch"] for row in rows], [float(row["speedup"]) for row in rows],
                      marker="o", color=color, label=f"k={k}")
        axes.axhline(1, color="gray", linewidth=1, linestyle="--")
        axes.set(xscale="log", ylim=(0.99, 1.36), xlabel="Queries per batch",
                 ylabel="Serial latency / warp-merge latency",
                 title="V5 warp-merge speedup on SIFT1M")
        axes.grid(alpha=0.2)
        axes.legend()
        figure.text(0.5, 0.01, "Same RTX 4000 Ada GPU and CUDA 13; medians of 5 runs; transfers included",
                    ha="center", fontsize=8)
        figure.tight_layout(rect=(0, 0.04, 1, 1))
        plot_path = Path("results/plots/v5_merge_speedup.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(plot_path, dpi=200)
        plt.close(figure)
        print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
