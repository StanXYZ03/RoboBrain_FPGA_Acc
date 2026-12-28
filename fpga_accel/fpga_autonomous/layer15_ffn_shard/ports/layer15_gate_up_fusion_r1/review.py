import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    evidence = args.report / 'nx_evidence'
    raw = evidence / 'forced_mmq'
    if read(evidence / 'VERIFIED_SHA256.json') != read(evidence / 'INTEGRITY_AFTER.json'):
        raise ValueError('input identity changed during the run')
    if read(raw / 'COUNTERS.json')['operator_graphs_completed'] != 1580:
        raise ValueError('incorrect scope coverage')
    timings = defaultdict(lambda: defaultdict(dict))
    with (raw / 'runs.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['phase'] == 'formal':
                key = (row['case_id'], int(row['text_rows']), int(row['visual_rows']))
                timings[key][row['arm']][int(row['repeat'])] = float(row['service_ms'])
    with (evidence / 'symbols.txt').open(encoding='utf-8') as stream:
        names = {}
        for line in stream:
            columns = line.split(None, 2)
            if len(columns) == 3 and columns[1] in {'T', 't', 'W', 'w'}:
                names[int(columns[0], 16)] = columns[2].strip()
    cases = []
    for (cid,text,visual), arms in sorted(timings.items(), key=lambda row: (row[0][1], -row[0][2])):
        baseline, packed = arms['separate'], arms['packed']
        if baseline.keys() != packed.keys() or len(baseline) != 63:
            raise ValueError('incorrect or incomplete paired repeats')
        reference = next(x for x in read(raw / (cid + '_numeric.json')) if x['visual_rows'] == visual)
        savings = [baseline[i] - packed[i] for i in baseline]
        grids = {}
        for arm in ('separate', 'packed'):
            trace = read(raw / f'{cid}_v{visual}_{arm}_trace.json')
            grids[arm] = [math.prod(k['grid']) for k in trace if names[k['function']].startswith('void mul_mat_q<(ggml_type)8, ')]
        if len(grids['separate']) != 3 or len(grids['packed']) != 2:
            raise ValueError('projection launch counts do not match graph treatments')
        cases.append(dict(case_id=cid,text_rows=text,exact_visual_rows=visual,main_cuda_ctas=grids,
                          separate_ms=statistics.median(baseline.values()),packed_ms=statistics.median(packed.values()),
                          paired_saving_ms=statistics.median(savings),positive_pairs=sum(x>0 for x in savings),
                          pairs=len(savings),bit_exact=reference['bit_exact'],relative_l2=reference['relative_l2']))
    status = 'NO_NET_GAIN_ON_REFILL' if all(c['paired_saving_ms'] <= 0 for c in cases if c['exact_visual_rows'] != 32) else 'REVIEW_REFILL_GAINS'
    result = dict(status=status,measurement_scope='real layer-15 NX FFN, same original Q8, GPU-resident',cases=cases,
                  one_time_weight_availability=read(raw/'METADATA.json')['weights'])
    with (args.report/'RESULT.json').open('x', encoding='utf-8') as output:
        json.dump(result,output,indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
