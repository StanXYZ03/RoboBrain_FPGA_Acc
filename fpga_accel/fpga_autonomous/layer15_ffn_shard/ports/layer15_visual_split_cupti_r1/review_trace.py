import argparse
import json
import math
from pathlib import Path


POLICIES = ('forced_mmq', 'stock')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def trace_details(kernels, policy):
    projection = []
    fixup = []
    for kernel in sorted(kernels, key=lambda k: (k['start'], k['correlation_id'])):
        if kernel['end'] <= kernel['start'] or any(count <= 0 for count in kernel['grid']):
            raise ValueError('invalid completed kernel activity')
        name = kernel['name'].lower()
        if policy == 'forced_mmq':
            if 'mul_mat_q_stream_k_fixup' in name:
                fixup.append(kernel)
            elif 'mul_mat_q' in name:
                projection.append(kernel)
        elif 'gemm' in name or 'gemv' in name or 'gemmk' in name:
            if 'reduce' in name or 'fixup' in name:
                fixup.append(kernel)
            else:
                projection.append(kernel)
    if len(projection) != 3:
        raise ValueError(f'expected three {policy} projection kernels, observed {len(projection)}')
    return dict(projection=projection, fixup=fixup, projection_ctas=[math.prod(k['grid']) for k in projection],
                fixup_ctas=sum(math.prod(k['grid']) for k in fixup), visible_driver_kernels=len(kernels))


def review(folder, nx_report):
    if read(folder / 'RUN_COMPLETE.json') != {'status': 'completed', 'FPGA_operations': 0}:
        raise ValueError('incomplete driver trace run')
    if read(folder / 'VERIFIED_SHA256.json') != read(folder / 'INTEGRITY_AFTER.json'):
        raise ValueError('input identities changed in driver trace run')
    report = {}
    for policy in POLICIES:
        source = folder / policy
        counters = read(source / 'COUNTERS.json')
        if counters['operator_graphs_started'] != 52 or counters['operator_graphs_completed'] != 52:
            raise ValueError('incorrect number of profiled graphs')
        cases = []
        for old_case in nx_report['policies'][policy]['cases']:
            cid = old_case['case_id']
            baseline = old_case['baseline_visual_rows']
            arms = {}
            for old_arm in old_case['arms']:
                visual = old_arm['nx_visual_rows']
                arm = 'full32' if visual == 32 else 'visual' + str(visual)
                file = source / f'{cid}_{arm}_cupti.json'
                measured = trace_details(read(file), policy)
                if policy == 'forced_mmq':
                    old_main = [k['ctas'] for k in old_arm['trace']['projection_launches']]
                    old_fix = sum(k['ctas'] for k in old_arm['trace']['split_k_fixes'])
                    if measured['projection_ctas'] != old_main or measured['fixup_ctas'] != old_fix:
                        raise ValueError('driver- and runtime-level MMQ counts disagree: ' + str(file))
                arms[visual] = measured
            base_count = sum(arms[baseline]['projection_ctas'])
            reductions = [baseline - visual for visual in range(baseline) if sum(arms[visual]['projection_ctas']) < base_count]
            cases.append(dict(case_id=cid, text_rows=old_case['text_rows'], baseline_visual_rows=baseline,
                              minimum_removed_visual_rows_for_cta_drop=min(reductions, default=None),
                              arms=arms))
        report[policy] = cases
    return {'kind': 'real CUDA driver activity, separate trace-only run', 'policies': report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    parser.add_argument('timing_result', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    outcome = review(args.evidence, read(args.timing_result))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(outcome, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
