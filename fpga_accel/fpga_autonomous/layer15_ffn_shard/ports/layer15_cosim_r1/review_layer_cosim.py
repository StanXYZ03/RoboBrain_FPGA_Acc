"""Replay Layer 15 scheduling using measured NX baselines and warm RTL cycles."""

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
NX_RESULTS = Path('reports/layer15_visual_split_r1/RESULT.json')
NX_RUNS = Path('reports/layer15_visual_split_r1/nx_evidence/forced_mmq/runs.csv')
FUSION_RESULTS = Path('reports/layer15_gate_up_fusion_r1/RESULT.json')
FUSION_RUNS = Path('reports/layer15_gate_up_fusion_r1/nx_evidence/forced_mmq/runs.csv')
CLOCK = Path('runs/layer15_zcu102_clock_divider_eco_r3/RESULT.json')
COLD = Path('runs/layer15_shard_delta_slot_batch_r1/RESULT.json')
PAYLOAD_CHECK = Path('runs/layer15_cosim_payload_r2/RESULT.json')
REQ_BYTES, REPLY_BYTES, FP32_BYTES = 2896, 10264, 10240
BASE_CHANNELS, FPGA_CHANNELS = 9728, 256
CHUNKS = (1, 2, 4, 8)
FPGA_BRANCH_COPIES = ('encode_d4_on_fpga_branch', 'assemble_request_on_fpga_branch',
                      'slice_request_on_fpga_branch', 'join_chunks_on_fpga_branch')


@dataclass(frozen=True)
class Link:
    wire_mbps: float
    ps_copy_gbps: float
    dma_setup_us: float
    board_check_us_per_row: float


@dataclass(frozen=True)
class Scenario:
    name: str
    link: Link
    nx_memory_gbps: float
    nx_fixed_us: float
    shared_fixed_us: float
    gpu_model: str


SCENARIOS = (
    Scenario('line_rate_and_proportional_gpu', Link(1000, 4, 8, 0.1), 51.2, 25, 100, 'proportional'),
    Scenario('reduced_bandwidth_and_proportional_gpu', Link(900, 2, 20, 0.25), 30, 40, 200, 'proportional'),
    Scenario('reduced_bandwidth_and_j_sensitive_gpu', Link(900, 2, 20, 0.25), 30, 40, 200, 'j_sensitive'),
)


def read(path):
    return json.loads((ROOT/path).read_bytes())


def fingerprint(path):
    with (ROOT/path).open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def tcp_ethernet_bytes(payload):
    # IPv4 and TCP with timestamp options: 52 bytes inside a 1500-byte MTU.
    # Account Ethernet header, FCS, preamble, and inter-frame gap per packet.
    mss = 1448
    full, tail = divmod(payload, mss)
    return full*(mss+90)+(max(84,tail+90) if tail else 0)


def link_time_ms(payload, link):
    return tcp_ethernet_bytes(payload)*8/(link.wire_mbps*1000)


def pipe(rows, chunk, rtl_ms, link):
    if rows % chunk or chunk not in rtl_ms:
        raise ValueError('all chunk sizes must have an exact warm RTL trace')
    request_bytes, reply_bytes = 12+REQ_BYTES*chunk, 4+REPLY_BYTES*chunk
    rx_ms, tx_ms = link_time_ms(request_bytes,link), link_time_ms(reply_bytes,link)
    board_ms = (request_bytes+reply_bytes)/(link.ps_copy_gbps*1e6)
    board_ms += (link.dma_setup_us+chunk*link.board_check_us_per_row)/1000
    receive_end = link_time_ms(16,link)
    prior_compute_start = prior_send_start = transmit_end = 0.
    samples = []
    for _ in range(rows//chunk):
        receive_end = max(receive_end,prior_compute_start)+rx_ms
        compute_start = max(receive_end,prior_send_start)
        compute_end = compute_start+rtl_ms[chunk]+board_ms
        send_start = max(compute_end,transmit_end)
        transmit_end = send_start+tx_ms
        samples.append((receive_end,compute_start,compute_end,send_start,transmit_end))
        prior_compute_start,prior_send_start=compute_start,send_start
    return {'fpga_branch_ms':transmit_end,'chunk_rows':chunk,'request_wire_bytes':tcp_ethernet_bytes(16)+len(samples)*tcp_ethernet_bytes(request_bytes),
            'reply_wire_bytes':len(samples)*tcp_ethernet_bytes(reply_bytes),'board_software_ms_per_chunk':board_ms,
            'rtl_dma_ms_per_chunk':rtl_ms[chunk], 'first_and_last_epochs_ms':[samples[0],samples[-1]]}


def traffic(rows, direct_payload):
    fp32, d4 = rows*FP32_BYTES, rows*2880
    request, reply = rows*REQ_BYTES, rows*REPLY_BYTES
    # Pack and chunk aggregation travel on the FPGA branch. Exact payload extraction
    # in the old path runs after the join, as do merge staging and FP32 addition.
    return {
        'prefix_input_device_copy':2*fp32,
        'extra_d4_read_and_write':fp32+d4,
        'd4_copy_to_host':2*d4,
        'prefix_output_device_copy':2*fp32,
        'copy_reply_to_fpga_tensor':2*fp32,
        'extra_fp32_add':3*fp32,
        'copy_contiguous_fp32_after_join':0 if direct_payload else 2*fp32,
        'encode_d4_on_fpga_branch':d4+request,
        'assemble_request_on_fpga_branch':2*request,
        'slice_request_on_fpga_branch':2*request,
        'join_chunks_on_fpga_branch':reply+fp32 if direct_payload else 2*reply,
    }


def pair(service_ms, index_ms, work_ms, rows, schedule, scenario, direct_payload, cold_rtl_ms):
    ledger=traffic(rows,direct_payload)
    branch_bytes=sum(ledger[name] for name in FPGA_BRANCH_COPIES)
    serial_bytes=sum(ledger.values())-branch_bytes
    serial_fixed=scenario.nx_fixed_us/1000
    serial=serial_bytes/(scenario.nx_memory_gbps*1e6)+serial_fixed
    branch=schedule['fpga_branch_ms']+branch_bytes/(scenario.nx_memory_gbps*1e6)
    shared_service=scenario.shared_fixed_us/1000
    common=index_ms+shared_service
    scalable_work=work_ms-shared_service if scenario.gpu_model=='proportional' else work_ms
    gpu_saving=scalable_work*FPGA_CHANNELS/BASE_CHANNELS
    transfer_budget=gpu_saving-serial_fixed
    nx_prefix=service_ms-common-gpu_saving
    if scalable_work<=0 or nx_prefix<=0:
        raise ValueError('GPU scenario would imply non-positive prefix or scalable work')
    hybrid=common+serial+max(branch,nx_prefix)
    cold_hybrid=common+serial+max(branch+cold_rtl_ms,nx_prefix)
    return {'gain_ms':service_ms-hybrid,'assumed_gpu_saving_ms':gpu_saving,'extra_serial_ms':serial,
            'fpga_branch_ms':branch,'nx_prefix_ms':nx_prefix,'hybrid_ms':hybrid,'reference_ms':service_ms,
            'fpga_budget_ms':service_ms-common-serial,'gpu_saving_needed_ms':serial,
            'fpga_headroom_ms':service_ms-common-serial-branch, 'cold_gain_ms':service_ms-cold_hybrid,
            'gain_if_fpga_instant_ms':gpu_saving-serial,
            'nx_break_even_memory_gbps':serial_bytes/(transfer_budget*1e6) if transfer_budget>0 else None,
            'fpga_limited':branch>nx_prefix}


def get_data(baseline):
    cases=read(NX_RESULTS)['policies']['forced_mmq']['cases']
    captured={}
    boundaries=[]
    for case in cases:
        base,=(arm for arm in case['arms'] if arm['rows_moved_vs_baseline']==0)
        j=base['trace']['projection_launches'][0]['J']
        j40 = [arm for arm in case['arms']
               if (arm['rows_moved_vs_baseline'] or 0) > 0
               and arm['trace']['projection_launches'][0]['J'] == 40]
        if j==48 and j40:
            boundary=min(j40,key=lambda arm:arm['rows_moved_vs_baseline'])
            boundaries.append(boundary['paired_nx_saving_ms']['median']/(48-40))
        captured[case['case_id']]={'visual_rows':base['nx_visual_rows'],'rows':base['nx_exact_rows'],
                                  'median_ms':base['timing_ms']['median'],'j':j,'pairs':[]}
    if len(boundaries)!=4:
        raise ValueError('expected four measured J48 to J40 transitions')
    runs = NX_RUNS
    expected_repeats = 19
    if baseline=='gate_up_separate':
        fused=read(FUSION_RESULTS)['cases']
        for name, case in captured.items():
            repeat,=(arm for arm in fused if arm['case_id']==name and arm['exact_visual_rows']==case['visual_rows'])
            if repeat['text_rows']+repeat['exact_visual_rows']!=case['rows'] or repeat['pairs']!=63 or not repeat['bit_exact']:
                raise ValueError('the independent NX repeat does not match the original exact-row geometry')
            case['median_ms']=repeat['separate_ms']
        runs=FUSION_RUNS
        expected_repeats=63
    with (ROOT/runs).open(newline='',encoding='utf-8') as stream:
        for sample in csv.DictReader(stream):
            case=captured[sample['case_id']]
            arm='separate' if baseline=='gate_up_separate' else f'visual{case["visual_rows"]}'
            if sample['phase']!='formal' or sample['arm']!=arm or int(sample['visual_rows'])!=case['visual_rows']:
                continue
            times=[float(sample[k]) for k in ('service_ms','index_upload_ms','compute_ms')]
            if not all(math.isfinite(t) and t>=0 for t in times) or abs(times[0]-times[1]-times[2])>1e-6:
                raise ValueError('inconsistent NX raw timings')
            case['pairs'].append(times)
    for case in captured.values():
        if len(case['pairs'])!=expected_repeats or abs(median(p[0] for p in case['pairs'])-case['median_ms'])>1e-9:
            raise ValueError('the strong NX raw baseline does not match the frozen review')
    return captured, median(boundaries)


def summarize(samples):
    fields=('gain_ms','extra_serial_ms','assumed_gpu_saving_ms','fpga_branch_ms','nx_prefix_ms','hybrid_ms',
            'fpga_budget_ms','gpu_saving_needed_ms','fpga_headroom_ms','cold_gain_ms','gain_if_fpga_instant_ms')
    budgets=[p['nx_break_even_memory_gbps'] for p in samples]
    return {'median':{field:median(p[field] for p in samples) for field in fields},
            'median_nx_break_even_memory_gbps':median(budgets) if None not in budgets else None,
            'positive_pairs':sum(p['gain_ms']>0 for p in samples),'pairs':len(samples),
            'minimum_gain_ms':min(p['gain_ms'] for p in samples),
            'positive_pairs_with_extra_50us':sum(p['gain_ms']>0.05 for p in samples),
            'cold_positive_pairs':sum(p['cold_gain_ms']>0 for p in samples),
            'still_nonpositive_pairs_if_fpga_instant':sum(p['gain_if_fpga_instant_ms']<=0 for p in samples),
            'fpga_limited_pairs':sum(p['fpga_limited'] for p in samples)}


def analyze(trace, baseline):
    rows=read(trace)
    if rows['status']!='REAL_WARM_CHUNK_RTL_PASS' or rows['fp32_words']!=38400:
        raise ValueError('the exact warm RTL service trace is required')
    clock, cold=read(CLOCK),read(COLD)
    if clock['status']!='DIVIDER_ECO_TIMING_PASS' or cold['status']!='PROJECTION_DELTA_SLOT_RTL_PASS':
        raise ValueError('expected the deployed candidate RTL and clock proof')
    period=clock['clocks']['compute_period_ns']
    cold_rtl_ms=cold['cold_cycles']*period/1e6
    rtl_ms={int(n):cycles*period/1e6 for n,cycles in rows['chunk_cycles'].items()}
    if sorted(rtl_ms) != list(CHUNKS):
        raise ValueError('the RTL trace does not cover each supported chunk size')
    payload=read(PAYLOAD_CHECK)
    if payload['status'] != 'PORTABLE_FP32_PAYLOAD_PASS' or payload['exact_batches'] != 20 or payload['late_failures_rejected'] != 8:
        raise ValueError('expected the captured payload and late failure checks')
    cases,j_slope=get_data(baseline)
    results={}
    for scenario in SCENARIOS:
        by_case={}
        for name, case in cases.items():
            count=case['rows']
            paths={n:pipe(count,n,rtl_ms,scenario.link) for n in CHUNKS}
            trials={}
            for direct in (False,True):
                key='direct_payload' if direct else 'current_reply_path'
                by_chunk={}
                for n, path in paths.items():
                    samples=[pair(base,index,compute if scenario.gpu_model=='proportional' else j_slope*case['j'],
                                  count,path,scenario,direct,cold_rtl_ms) for base,index,compute in case['pairs']]
                    by_chunk[n]=summarize(samples)
                trials[key]={'chunks':by_chunk,'byte_ledger':traffic(count,direct)}
            by_case[name]={'baseline_median_ms':case['median_ms'],'selected_rows':count,'per_chunk':paths,'results':trials}
        aggregate={}
        for path in ('current_reply_path','direct_payload'):
            for n in CHUNKS:
                series=[case['results'][path]['chunks'][n] for case in by_case.values()]
                aggregate[f'{path}_{n}']={
                    'case_median_gain_range_ms':[min(c['median']['gain_ms'] for c in series),
                                                 max(c['median']['gain_ms'] for c in series)],
                    'minimum_gain_ms':min(c['minimum_gain_ms'] for c in series),
                    **{k:sum(c[k] for c in series) for k in ('pairs','positive_pairs',
                        'positive_pairs_with_extra_50us','cold_positive_pairs','fpga_limited_pairs',
                        'still_nonpositive_pairs_if_fpga_instant')},
                }
        results[scenario.name]={'parameters':asdict(scenario),'cases':by_case,'aggregate':aggregate}
    # The no-overlap mode must serialize the entire request and entire reply. In
    # between, the single physical core must run every row's internal service window.
    minimum_core_ms=min(entry[3] for entry in rows['row_cycles'])*period/1e6
    whole={name: (16+count['rows']*(REQ_BYTES+REPLY_BYTES))*8/1e6+count['rows']*minimum_core_ms
           for name,count in cases.items()}
    robust_paths=[key for key in next(iter(results.values()))['aggregate']
                  if all(value['aggregate'][key]['positive_pairs']==value['aggregate'][key]['pairs']
                         for value in results.values())]
    inputs = [trace,CLOCK,COLD,NX_RESULTS,NX_RUNS,PAYLOAD_CHECK]
    if baseline=='gate_up_separate':
        inputs.extend((FUSION_RESULTS,FUSION_RUNS))
    return {'status':'CONDITIONAL_LAYER15_COSIM', 'nx_baseline':baseline, 'physical_pairs':0, 'prefix_times_measured':False,
            'whole_model_net_speedup_ms':None,
            'steady_state_paths_positive_for_all_assumed_scenarios':robust_paths,
            'inputs':{str(path):fingerprint(path) for path in inputs},
            'measured_rtl_chunk_ms':rtl_ms, 'observed_j48_to_j40_ms_per_tile_column':j_slope,
            'warm_compute_reads_resident_q8_weights':True, 'cold_fpga_rtl_load_ms':cold_rtl_ms,
            'whole_frame_optimistic_fpga_branch_ms':whole,
            'interpretation': ['NX complete same-input times and warm FPGA RTL cycles are measured in their respective contexts.',
                'Prefix acceleration is a hypothesis because NX was measured for token geometry, without a matched 9472-channel run.',
                'Rates, fixed delays and shared non-overlap costs in the scenarios are adjustable hypotheses, not measurements.',
                'The link simulation permits full duplex with one bounded chunk in flight to each worker. TCP acknowledgements and OS jitter are not simulated.',
                'Cold adds the measured RTL load before serving FPGA rows. Cold weight-file reads and setup outside RTL are not charged in this lower estimate.',
                'Direct payload removes one post-join copy and passed a portable captured-frame check. The NX CUDA executable was not changed or timed.',
                'FP32 payload equality establishes shard and transport fidelity. Mixed versus NX model outputs remain unmeasured.'],
            'scenarios':results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path,help='warm RTL RESULT.json relative to fpga_local')
    parser.add_argument('output',type=Path)
    parser.add_argument('--nx-baseline',choices=('visual_split','gate_up_separate'),default='gate_up_separate')
    args=parser.parse_args()
    result=analyze(args.trace,args.nx_baseline)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')


if __name__=='__main__':
    main()
