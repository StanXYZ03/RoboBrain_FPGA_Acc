import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import statistics


PROJECTION = re.compile(r'^void mul_mat_q<\(ggml_type\)8, (\d+), (true|false)>\(')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_symbols(path):
    symbols = {}
    with path.open(encoding='utf-8') as rows:
        for row in rows:
            fields = row.split(None, 2)
            if len(fields) == 3 and fields[1] in {'t', 'T', 'w', 'W'}:
                symbols[int(fields[0], 16)] = fields[2].rstrip()
    return symbols


def trace(path, symbols):
    result = {'projection_launches': [], 'split_k_fixes': [], 'observed_other_kernels': []}
    for kernel in read(path):
        if kernel['status']:
            raise ValueError('failed launch in ' + str(path))
        name = symbols.get(kernel['function'])
        if not name:
            raise ValueError('unresolved CUDA host stub in ' + str(path))
        kernel.update(kernel=name, ctas=math.prod(kernel['grid']))
        match = PROJECTION.match(name)
        if match:
            kernel['J'] = int(match[1])
            result['projection_launches'].append(kernel)
        elif 'mul_mat_q' in name and 'fixup' in name:
            result['split_k_fixes'].append(kernel)
        else:
            result['observed_other_kernels'].append(kernel)
    projections = result['projection_launches']
    result['main_ctas'] = sum(k['ctas'] for k in projections) if len(projections) == 3 else None
    return result


def stats(values):
    return {'n': len(values), 'median': statistics.median(values),
            'min': min(values), 'max': max(values),
            'p95_nearest_rank': sorted(values)[math.ceil(len(values) * 0.95) - 1]}


def rows(folder):
    groups = defaultdict(lambda: defaultdict(dict))
    with (folder / 'runs.csv').open(newline='', encoding='utf-8') as source:
        for row in csv.DictReader(source):
            if row['phase'] == 'formal':
                arm = groups[row['case_id']][int(row['visual_rows'])]
                repeat = int(row['repeat'])
                if repeat in arm:
                    raise ValueError('duplicate repeat')
                arm[repeat] = {field: float(row[field]) for field in (
                    'index_upload_ms', 'compute_ms', 'service_ms', 'freq_before', 'freq_after')}
    return groups


def policy_results(folder, manifest, symbols):
    groups = rows(folder)
    metadata = read(folder / 'METADATA.json')
    formal = metadata['formal_repeats']
    counter = read(folder / 'COUNTERS.json')
    if not (counter['operator_graphs_completed'] == counter['operator_graphs_started'] == metadata['graph_cap']):
        raise ValueError('incomplete selected-row sweep')
    results = []
    for case in manifest['cases']:
        cid = case['case_id']
        baseline = case['refill_visual_rows']
        timed = groups[cid]
        if set(timed) != set(range(baseline + 1)) | {32}:
            raise ValueError('incomplete treatment coverage for ' + cid)
        numeric = {item['arm']: item for item in read(folder / (cid + '_numeric.json'))}
        arms = []
        for visual, observations in sorted(timed.items()):
            name = 'full32' if visual == 32 else 'visual' + str(visual)
            ids = read(folder / (cid + '_' + name + '_ids.json'))
            if set(observations) != set(timed[baseline]) or len(observations) != formal:
                raise ValueError('unpaired repeats')
            expected_ids = list(range(32, case['rows'])) + (
                [0, 8, 16, 24] + [i for i in range(32) if i % 8])[:visual]
            if visual != 32 and ids != expected_ids:
                raise ValueError('wrong selected row identities')
            report = trace(folder / (cid + '_' + name + '_trace.json'), symbols)
            if metadata['policy'] == 'forced_mmq' and len(report['projection_launches']) != 3:
                raise ValueError('cannot verify the three isolated MMQ projections')
            exact_rows = case['text_rows'] + visual
            for projection in report['projection_launches']:
                projection['logical_token_tiles'] = math.ceil(exact_rows / projection['J'])
            service = [row['service_ms'] for row in observations.values()]
            delta = [timed[baseline][key]['service_ms'] - row['service_ms']
                     for key, row in observations.items()]
            arms.append({'nx_visual_rows': visual, 'nx_exact_rows': exact_rows,
                         'rows_moved_vs_baseline': baseline - visual if visual <= baseline else None,
                         'row_identity': ids, 'trace': report, 'timing_ms': stats(service),
                         'compute_ms': stats([row['compute_ms'] for row in observations.values()]),
                         'index_upload_ms': stats([row['index_upload_ms'] for row in observations.values()]),
                         'gpu_freq_before_hz': stats([row['freq_before'] for row in observations.values()]),
                         'gpu_freq_after_hz': stats([row['freq_after'] for row in observations.values()]),
                         'paired_nx_saving_ms': stats(delta),
                         'positive_pairs': sum(value > 0 for value in delta),
                         'numeric': numeric.get(name)})
        baseline_arm = next(arm for arm in arms if arm['nx_visual_rows'] == baseline)
        tested = [arm for arm in arms if arm['nx_visual_rows'] < baseline]
        base_ctas = baseline_arm['trace']['main_ctas']
        reductions = [arm['rows_moved_vs_baseline'] for arm in tested
                      if base_ctas is not None and arm['trace']['main_ctas'] is not None
                      and arm['trace']['main_ctas'] < base_ctas]
        results.append({'case_id': cid, 'text_rows': case['text_rows'], 'baseline_visual_rows': baseline,
                        'minimum_moved_rows_for_main_cta_drop': min(reductions, default=None),
                        'native_capture_error': read(folder / (cid + '_native_error.json')),
                        'arms': arms})
    return {'counters': counter, 'metadata': metadata, 'cases': results}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('evidence', type=Path)
    p.add_argument('manifest', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    symbols = load_symbols(args.evidence / 'symbols.txt')
    manifest = read(args.manifest)
    result = {'measurement_scope': 'actual NX-only isolated layer 15 FFN replay',
              'two_board_end_to_end_ms': None, 'fpga_weight_read_ms': None,
              'nx_zcu102_transport_ms': None, 'hybrid_merge_ms': None,
              'policies': {name: policy_results(args.evidence / name, manifest, symbols)
                           for name in ('forced_mmq', 'stock')}}
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
