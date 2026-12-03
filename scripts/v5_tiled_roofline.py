"""Verify and publish the final V5 roofline archive, without GPU execution.

Run locally: python3 scripts/v5_tiled_roofline.py --publish --plot
Benchmark CSVs are never modified. SFF diagnostics and the earlier direct
profile remain distinct from this full-size Ada final tiled profile.
"""
import argparse
import csv
import os
from pathlib import Path
import re

from roofline import OUT_FIELDS, SUMMED, fmt, read_ncu_raw, summarize


def write_rows(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def verify(directory):
    raw = directory / 'v5_b1000_k10_raw.csv'
    launches = list(read_ncu_raw(raw))
    if len(launches) != 33:
        raise ValueError('Expected all 33 launches, without truncation')
    for launch in launches:
        if launch.get('device') != 'NVIDIA RTX 4000 Ada Generation':
            raise ValueError('Final roofline requires full-size Ada')
        if any(metric not in launch for metric in SUMMED):
            raise ValueError('Missing time, FP32 instruction or memory-traffic counters')
    rows = summarize(str(raw))
    counts = {r['kernel']: r['launches'] for r in rows}
    if counts != {'v5_norms_kernel': 9, 'v5_tiled_chunks<64, 128>': 8, 'merge_groups': 16}:
        raise ValueError(f'Unexpected kernel counts: {counts}')
    for row in rows:
        if row['time_ms'] <= 0 or row['peak_gflops'] <= 0 or row['peak_dram_gbs'] <= 0:
            raise ValueError('Missing valid time or profiling-clock peaks')
    log = (directory / 'job-138727.txt').read_text()
    if ('GPU-aa74fa1f-f0dd-1da5-1868-2960590c9d8f' not in log or
            'name=NVIDIA RTX 4000 Ada Generation compute_cap=8.9' not in log or
            log.count('tie-aware recall@10: 1.0000') != 2 or
            '== roofline summary' not in log):
        raise ValueError('Missing GPU identity, correctness or profile-completion evidence')
    if not re.search(r'0ade198e4333bfc1987435b16b7c3cbb9bbcf459',
                     (directory / 'source-confirmation.txt').read_text()):
        raise ValueError('Missing source confirmation')
    formatted = [{key: fmt(row[key]) for key in OUT_FIELDS} for row in rows]
    write_rows(directory / 'roofline.csv', formatted, OUT_FIELDS)
    resource_fields = ['launch__registers_per_thread', 'launch__registers_per_thread_allocated',
                       'launch__shared_mem_per_block_allocated', 'launch__shared_mem_config_size',
                       'launch__occupancy_limit_registers', 'launch__occupancy_limit_shared_mem']
    resources = []
    for launch in launches:
        if launch['kernel'].startswith('v5_tiled_chunks'):
            if any(field not in launch for field in resource_fields):
                raise ValueError('Missing tiled-kernel resource metadata')
            resources.append(dict(kernel=launch['kernel'], **{field: int(launch[field]) for field in resource_fields}))
    write_rows(directory / 'launch_resources.csv', resources, ['kernel', *resource_fields])
    return formatted, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('results/v5_warp_tiled/roofline-138727'))
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    formatted, rows = verify(args.directory)
    total = sum(r['time_ms'] for r in rows)
    for row in rows:
        print(f"{row['kernel']}: {row['launches']} launches, {row['time_ms']:.6f} ms, "
              f"AI={row['ai_flop_per_byte']:.6f}, {row['achieved_gflops']:.3f} GFLOP/s, "
              f"{row['achieved_dram_gbs']:.3f} GB/s, {100*row['time_ms']/total:.3f}% kernel time")
    if args.publish:
        path = Path('results/roofline.csv')
        with path.open(newline='') as stream:
            existing = list(csv.DictReader(stream))
        # Replace this profile only; preserve teammate and historical profiles.
        output = [r for r in existing if r['profile'] != 'v5_b1000_k10'] + formatted
        write_rows(path, output, OUT_FIELDS)
        print('Published final profile without modifying benchmark timings')
    if args.plot:
        if not args.publish:
            parser.error('--plot requires --publish so the plot uses verified rows')
        cache = Path('build/matplotlib-cache'); cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault('MPLCONFIGDIR', str(cache.resolve()))
        from plot import plot_roofline, read_csv
        plot_roofline(read_csv('results/roofline.csv'), read_csv('results/micro.csv'), 'results/plots')


if __name__ == '__main__':
    main()
