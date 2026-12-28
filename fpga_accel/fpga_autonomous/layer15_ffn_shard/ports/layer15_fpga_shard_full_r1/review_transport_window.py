"""Check a warm Layer 15 scheduling window using public protocol geometry and prior runs."""

import argparse
import hashlib
import json
from pathlib import Path


FPGA_LOCAL = Path(__file__).resolve().parents[2]
NX_RESULT = Path('reports/layer15_visual_split_r1/RESULT.json')
ROUTED_160_SIMULATION = Path('runs/layer15_full_shard_batch_axis_ram_overlap_serial_load_r1/RESULT.json')
REPAIRED_200_SIMULATION = Path(
    'runs/layer15_full_shard_batch_axis_ram_overlap_serial_load_pipelined_scan_r1/RESULT.json'
)
ROW_REQUEST_BYTES = 2896
ROW_REPLY_BYTES = 10264
BATCH_HEADER_BYTES = 8
SOCKET_LENGTH_BYTES = 4
PIPELINE_ENVELOPE_BYTES = 12
LINK_BITS_PER_SECOND = 1_000_000_000


def load(path):
    raw = (FPGA_LOCAL / path).read_bytes()
    return json.loads(raw), {'path': path.as_posix(), 'sha256': hashlib.sha256(raw).hexdigest()}


def serialization_ms(size):
    return size * 8 / LINK_BITS_PER_SECOND * 1000


def predict_transport(rows, chunk_rows, frequency, two_row_cycles, pipelined):
    request_done = serialization_ms(PIPELINE_ENVELOPE_BYTES + SOCKET_LENGTH_BYTES) if pipelined else 0.0
    compute_done = response_done = 0.0
    request_bytes = PIPELINE_ENVELOPE_BYTES + SOCKET_LENGTH_BYTES if pipelined else 0
    response_bytes = 0
    for start in range(0, rows, chunk_rows):
        size = min(rows - start, chunk_rows)
        request = SOCKET_LENGTH_BYTES + BATCH_HEADER_BYTES + size * ROW_REQUEST_BYTES
        response = SOCKET_LENGTH_BYTES + size * ROW_REPLY_BYTES
        request_bytes += request
        response_bytes += response
        request_done += serialization_ms(request)
        compute_done = max(compute_done, request_done) + size * two_row_cycles / 2 / (frequency * 1000)
        response_done = max(response_done, compute_done) + serialization_ms(response)
    return {
        'chunk_rows': chunk_rows,
        'request_bytes': request_bytes,
        'response_bytes': response_bytes,
        'predicted_branch_ms': round(response_done, 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    nx, nx_source = load(NX_RESULT)
    arm_inputs = []
    for frequency, path in ((160, ROUTED_160_SIMULATION), (200, REPAIRED_200_SIMULATION)):
        simulation, source = load(path)
        if simulation['exact_fp32_words_transmitted'] != 5120 or simulation['fixture_replaces_compute']:
            raise ValueError('Expected a two-row real-compute simulation')
        arm_inputs.append((frequency, simulation['first_two_row_rtl_cycles'], source))

    cases = []
    for case in nx['policies']['forced_mmq']['cases']:
        baseline, = (arm for arm in case['arms'] if arm['rows_moved_vs_baseline'] == 0)
        rows = baseline['nx_exact_rows']
        reference_ms = baseline['timing_ms']['median']
        clocks = []
        for frequency, cycles, source in arm_inputs:
            serial = predict_transport(rows, rows, frequency, cycles, pipelined=False)
            chunks = [predict_transport(rows, size, frequency, cycles, pipelined=True)
                      for size in range(1, rows + 1)]
            best = min(chunks, key=lambda item: item['predicted_branch_ms'])
            clocks.append({
                'nominal_fpga_mhz': frequency,
                'observed_rtl_two_row_cycles': cycles,
                'rtl_source': source,
                'raw_one_frame': serial,
                'raw_chunk_models': chunks,
                'raw_fastest_modeled_chunk': best,
                'reference_nx_minus_fastest_fpga_branch_ms': round(reference_ms - best['predicted_branch_ms'], 6),
            })
        cases.append({
            'case_id': case['case_id'],
            'exact_rows': rows,
            'nx_reference_median_ms': reference_ms,
            'one_frame_link_serialization_floor_ms': round(serialization_ms(
                2 * SOCKET_LENGTH_BYTES + BATCH_HEADER_BYTES + rows * (ROW_REQUEST_BYTES + ROW_REPLY_BYTES)
            ), 6),
            'clocks': clocks,
        })

    result = {
        'status': 'TRANSPORT_SCHEDULE_SCREEN_ONLY',
        'link_bits_per_second_assumed': LINK_BITS_PER_SECOND,
        'nx_reference_source': nx_source,
        'model_scope': [
            'Full-duplex line-rate serialization of application frames, excluding TCP/Ethernet overhead.',
            'Board computation starts after its entire chunk request is received. The reply starts after chunk DMA completion.',
            'Compute time is linearly extrapolated from two real rows in RTL, including their recorded test stalls.',
            'Receive, compute, and transmit may overlap across chunks without buffer or thread scheduling costs.',
            'GPU preparation, NX prefix, DMA software costs, merge and writeback are unmeasured and excluded.',
            'The earlier NX replay is a reference. Every paired baseline and candidate must be measured together.',
        ],
        'cases': cases,
        'physical_pairs': 0,
        'verified_net_speedup_ms': None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
