"""Verify/publish the final full-size Ada tiled-V5 sweep (no GPU execution).

Run locally: python3 scripts/v5_tiled_results.py --promote --plot
The original direct-distance sweeps remain historical results.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import re


FIELDS = ['version', 'batch', 'k', 'latency_ms', 'throughput_qps', 'recall_at_k']
LABELS = ('v4-reference', 'v5-warp-tiled', 'v5-direct')
CASES = {(str(b), str(k)) for b in (1, 10, 100, 1000, 10000) for k in (10, 100)}


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def verify(folder):
    rows = list(csv.DictReader((folder / 'benchmark.csv').open()))
    expected = {(label, b, k) for label in LABELS for b, k in CASES}
    points = {(r['version'], r['batch'], r['k']): r for r in rows}
    if len(rows) != 30 or set(points) != expected:
        raise ValueError('Expected exactly 30 distinct benchmark configurations')
    log = (folder / f'job-{folder.name}.txt').read_text()
    required = ('name=NVIDIA RTX 4000 Ada Generation compute_cap=8.9',
                'PASS: all V5 correctness cases', 'PASS: all V5 sanitizer cases',
                'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)',
                'PASS: tiled tests, sanitizer checks, and comparison sweep completed')
    if any(text not in log for text in required) or 'MISMATCH' in log:
        raise ValueError('Missing full-size Ada validation evidence')
    # Jobs that request several GPUs list every allocated card (possibly an
    # idle SFF), then must show exactly one CUDA-visible full-size Ada.
    # Older single-GPU jobs must not mention SFF at all.
    if 'Selected allocated GPU' in log:
        if 'CUDA-visible device count=1' not in log or \
                not re.search(r'CUDA device=0 name=NVIDIA RTX 4000 Ada Generation ', log):
            raise ValueError('Selected GPU is not the only visible full-size Ada')
    elif 'SFF Ada Generation' in log:
        raise ValueError('Single-GPU job ran on an SFF card')
    if log.count('ERROR SUMMARY: 0 errors') != 2 or log.count('PASS: all V5 sanitizer cases') != 3:
        raise ValueError('Missing memcheck/synccheck or sanitizer completion')
    # Slurm accounting was archived for job 138671; later logs end with the
    # script's final PASS line, which set -e only reaches on success.
    accounting_path = folder / 'accounting.txt'
    if accounting_path.exists():
        accounting = accounting_path.read_text()
        if not re.search(r'^' + re.escape(folder.name) + r'\s+COMPLETED\s+0:0\s', accounting, re.M):
            raise ValueError('Missing successful Slurm accounting')
    pattern = (r'\[(v4-reference|v5-warp-tiled|v5-direct)\] N=1000000 d=128 batch=(\d+) k=(\d+)'
               r'.*?latency ms: median ([\d.]+).*?\((\d+) runs\)'
               r'.*?throughput: ([\d.]+) queries/s\s+recall@\d+: ([\d.]+)'
               r'.*?tie-aware recall@\d+: ([\d.]+)\s+\(misses (\d+): (\d+) tied with '
               r'k-th true distance, (\d+) farther, (\d+) invalid/duplicate ids\)')
    matches = re.findall(pattern, log, re.S)
    if len(matches) != 30 or {(r[0], r[1], r[2]) for r in matches} != expected:
        raise ValueError('Missing or duplicate benchmark output in log')
    validation = []
    for label, b, k, ms, repeat, qps, recall, tie, misses, tied, farther, invalid in matches:
        row = points[label, b, k]
        if repeat != '5' or tie != '1.0000' or farther != '0' or invalid != '0' or misses != tied:
            raise ValueError(f'Benchmark validation failed: {label}, {b}, {k}')
        for field, value in [('latency_ms', ms), ('throughput_qps', qps), ('recall_at_k', recall)]:
            if not math.isfinite(float(row[field])) or row[field] != value:
                raise ValueError(f'CSV/log mismatch: {field}, {label}, {b}, {k}')
        if float(ms) <= 0 or float(qps) <= 0:
            raise ValueError('Non-positive latency or throughput')
        validation.append(dict(version=label, batch=b, k=k, tie_aware_recall=tie,
                               misses=misses, tied=tied, farther=farther, invalid_or_duplicate=invalid))
    write_csv(folder / 'validation.csv', validation, list(validation[0]))
    comparison = []
    for b, k in sorted(CASES, key=lambda x: (int(x[1]), int(x[0]))):
        v4, v5, direct = [float(points[label, b, k]['latency_ms']) for label in LABELS]
        comparison.append(dict(batch=b, k=k, v4_ms=f'{v4:.3f}', v5_ms=f'{v5:.3f}',
                               direct_ms=f'{direct:.3f}', v4_over_v5=f'{v4/v5:.6f}',
                               direct_over_v5=f'{direct/v5:.6f}'))
    write_csv(folder / 'comparison.csv', comparison, list(comparison[0]))
    return rows, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('results/v5_warp_tiled/138974'))
    parser.add_argument('--promote', action='store_true')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    rows, comparison = verify(args.directory)
    print('Verified 30 five-run configurations, full-size Ada, successful job and tie-aware recall 1.0.')
    for row in comparison:
        print(f"B={row['batch']:>5} k={row['k']:>3} V4/V5={row['v4_over_v5']}x")
    if args.promote:
        official = Path('results/benchmark.csv')
        old = list(csv.DictReader(official.open()))
        legacy = args.directory.parent / 'legacy_shared_v5.csv'
        if not legacy.exists():
            write_csv(legacy, [r for r in old if r['version'] == 'v5'], FIELDS)
        promoted = [dict(r, version='v5') for r in rows if r['version'] == 'v5-warp-tiled']
        write_csv(official, [r for r in old if r['version'] != 'v5'] + promoted, FIELDS)
        print('Published ten current v5 rows; preserved other versions and archived earlier v5 rows.')
    if args.plot:
        cache = Path('build/matplotlib-cache'); cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault('MPLCONFIGDIR', str(cache.resolve()))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for col, k in enumerate(('10', '100')):
            for label, title, color in zip(LABELS, ('V4 tiled (4x4 kernel)','V5 tiled + fused top-k', 'V5 direct baseline'),
                                            ('#2871b5', '#16846a', '#b46c27')):
                selected = sorted((r for r in rows if r['version'] == label and r['k'] == k),
                                  key=lambda r: int(r['batch']))
                axes[0, col].plot([int(r['batch']) for r in selected],
                                  [float(r['throughput_qps']) for r in selected],
                                  marker='o', color=color, label=title)
            axes[0, col].set(xscale='log', yscale='log', ylabel='Queries / second', title=f'k = {k}')
            axes[0, col].legend(fontsize=8)
            selected = [r for r in comparison if r['k'] == k]
            axes[1, col].plot([int(r['batch']) for r in selected],
                              [float(r['v4_over_v5']) for r in selected], marker='o', color='#16846a')
            axes[1, col].axhline(1, color='gray', linestyle='--', linewidth=1)
            axes[1, col].set(xscale='log', xlabel='Queries per batch', ylabel='V4 latency / V5 latency')
            for row in (0, 1): axes[row, col].grid(alpha=.2)
        fig.suptitle('SIFT1M exact search: tiled V5 final comparison')
        fig.text(.5, .015, f'Job {args.directory.name} | Same full-size RTX 4000 Ada allocation | CUDA 13 | Five-run medians | Transfers included',
                 ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, .96))
        output = Path('results/plots/v5_tiled_final.png'); output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180); plt.close(fig)
        print('Wrote', output)


if __name__ == '__main__':
    main()
