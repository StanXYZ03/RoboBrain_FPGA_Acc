"""Audit a completed physical Layer 15 replay and summarize paired wall times."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median


HYBRID_PHASES = ('prep_ms', 'pack_ms', 'fpga_link_ms', 'nx_prefix_ms', 'merge_stage_ms', 'merge_and_scatter_ms')


def review(directory):
    receipt = json.loads((directory / 'COMPLETE.json').read_text(encoding='utf-8'))
    if receipt['status'] != 'PHYSICAL_LAYER15_REPLAY_COMPLETE' or receipt['full_model_calls'] != 0:
        raise ValueError('wrong physical replay receipt')
    table = directory / 'PAIRS.csv'
    with table.open(newline='', encoding='utf-8') as stream:
        by_case = {}
        for row in csv.DictReader(stream):
            runs = by_case.setdefault(row['case_id'], {})
            repeat = int(row['repeat'])
            order = 'HYB_NX' if repeat % 2 else 'NX_HYB'
            phase = 'gate' if repeat == 0 else 'warmup' if repeat <= 5 else 'formal'
            if repeat in runs or order != row['order'] or phase != row['phase']:
                raise ValueError('duplicate, unpaired or out-of-order replay row')
            wall = tuple(float(row[k]) for k in ('nx_ms', 'hybrid_ms', 'relative_l2'))
            if not all(map(math.isfinite, wall)) or min(wall[:2]) <= 0 or not 0 <= wall[2] <= 2e-5:
                raise ValueError('nonfinite time or failed same-precision replay')
            phases = {name: float(row[name]) for name in HYBRID_PHASES}
            if any(not math.isfinite(value) or value < 0 for value in phases.values()):
                raise ValueError('invalid hybrid phase time')
            phases['parallel_window_minimum_ms'] = max(phases['pack_ms'] + phases['fpga_link_ms'], phases['nx_prefix_ms'])
            accounted = (phases['prep_ms'] + phases['parallel_window_minimum_ms'] +
                         phases['merge_stage_ms'] + phases['merge_and_scatter_ms'])
            if accounted > wall[1] + 1e-6:
                raise ValueError('phase times cannot fit inside the measured hybrid wall time')
            phases['unattributed_overhead_ms'] = max(0., wall[1] - accounted)
            rows, exact = int(row['rows']), int(row['selected'])
            if rows not in range(68, 73) or exact != (40 if rows == 68 else 48):
                raise ValueError('unexpected original exact-row selection')
            runs[repeat] = (*wall, phases)
    pairs = int(receipt['pairs_per_case'])
    if len(by_case) != 5 or pairs != 19 or any(set(runs) != set(range(6+pairs)) for runs in by_case.values()):
        raise ValueError('incomplete paired replay')

    rng = random.Random(8135)
    cases = []
    for case, runs in sorted(by_case.items()):
        formal = [runs[i] for i in range(6, 6+pairs)]
        savings = [nx-hybrid for nx, hybrid, _, _ in formal]
        resampled = sorted(median(rng.choices(savings, k=pairs)) for _ in range(10000))
        interval = [resampled[249], resampled[9749]]
        cases.append({'case_id':case, 'pairs':pairs, 'nx_median_ms':median(p[0] for p in formal),
                      'hybrid_median_ms':median(p[1] for p in formal), 'median_paired_savings_ms':median(savings),
                      'bootstrap_median_savings_95pct_ms':interval, 'positive_pairs':sum(x>0 for x in savings),
                      'maximum_relative_l2':max(p[2] for p in runs.values()),
                      'median_hybrid_phases_ms':{key:median(p[3][key] for p in formal) for key in formal[0][3]}})
    return {'scope':'physical Layer 15 only', 'input_sha256':hashlib.sha256(table.read_bytes()).hexdigest(),
            'strong_positive_in_all_cases':all(c['bootstrap_median_savings_95pct_ms'][0]>0 for c in cases),
            'full_model_speedup_measured':False, 'cases':cases}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('paired_result_directory', type=Path)
    args = parser.parse_args()
    result = review(args.paired_result_directory)
    with (args.paired_result_directory / 'PAIRED_AUDIT.json').open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
