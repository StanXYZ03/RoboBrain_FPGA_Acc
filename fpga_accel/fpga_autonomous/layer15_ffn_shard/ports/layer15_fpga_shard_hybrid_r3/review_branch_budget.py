"""Use matched Layer 15 measurements to tell which side limits an offload."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'layer15_fpga_shard_hybrid_r2'))
from review_pairs import review


def budget(row):
    nx = float(row['nx_ms'])
    hybrid = float(row['hybrid_ms'])
    prefix = float(row['nx_prefix_ms'])
    fpga = float(row['pack_ms']) + float(row['fpga_link_ms'])
    serial = sum(float(row[name]) for name in ('prep_ms', 'merge_stage_ms', 'merge_and_scatter_ms'))
    fixed = hybrid - max(prefix, fpga)
    return {
        'fpga_branch_ms': fpga,
        'nx_prefix_ms': prefix,
        'nx_compute_budget_saved_ms': nx - prefix,
        'recorded_serial_phases_ms': serial,
        'outer_and_serial_overhead_ms': fixed,
        'zero_fpga_hybrid_ms_with_fixed_observed_overhead': prefix + fixed,
        'headroom_with_zero_fpga_ms': nx - prefix - fixed,
        'headroom_with_zero_fpga_and_only_recorded_serial_ms': nx - prefix - serial,
        'maximum_fpga_branch_to_match_nx_ms': nx - fixed,
        'actual_paired_savings_ms': nx - hybrid,
    }


def summarize(formal):
    samples = [budget(row) for row in formal]
    return {
        'pairs': len(samples),
        'median_ms': {name: median(sample[name] for sample in samples) for name in samples[0]},
        'fpga_branch_longer_pairs': sum(p['fpga_branch_ms'] > p['nx_prefix_ms'] for p in samples),
        'nx_branch_longer_pairs': sum(p['fpga_branch_ms'] < p['nx_prefix_ms'] for p in samples),
        'instantaneous_fpga_still_has_no_gain_pairs': sum(p['headroom_with_zero_fpga_ms'] <= 0 for p in samples),
        'instantaneous_fpga_still_has_no_gain_ignoring_unattributed_pairs': sum(
            p['headroom_with_zero_fpga_and_only_recorded_serial_ms'] <= 0 for p in samples),
    }


def analyze(directory):
    audited = review(directory)
    raw = (directory / 'PAIRS.csv').read_bytes()
    if hashlib.sha256(raw).hexdigest() != audited['input_sha256']:
        raise ValueError('paired replay changed during validation')
    cases = {}
    with io.StringIO(raw.decode('utf-8'), newline='') as table:
        for row in csv.DictReader(table):
            if row['phase'] == 'formal':
                cases.setdefault(row['case_id'], []).append(row)
    return {
        'scope': 'paired Layer 15 trace only', 'full_model_speedup_measured': False,
        'input_sha256': audited['input_sha256'],
        'counterfactual': ('The FPGA branch is assigned zero time while the observed NX prefix and other costs '
                           'are held fixed. This attributes the measured schedule and gives no estimate of contention changes.'),
        'cases': {name: summarize(rows) for name, rows in cases.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paired_directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = analyze(args.paired_directory)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
