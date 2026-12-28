"""Prepare and verify FPGA link smoke tests using original Layer 15 activations."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

from shard_wire import BATCH_MAGIC, HEADER, OUTPUT, OUTPUTS, RESPONSE_MAGIC, ROW, ROW_REPLY_BYTES, TRAILER, decode, row_packet


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'layer15_fpga_neuron_shard_r1'))
from make_fixture import quantize_groups

ACTIVATIONS = Path('reports/layer15_fpga_neuron_shard_r1')
NX_RESULTS = Path('reports/layer15_visual_split_r1/RESULT.json')
CPU_AUDIT = Path('runs/layer15_shard_numeric_payload_r1')
RTL_FIXTURE = Path('runs/layer15_shard_host_wire_r4')
CASES = (('vsr-zs-train-2930', 0, 40), ('vsr-zs-train-3344', 39, 48))
FIRST_TAG = 0xfffffff0


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(source, expected=None):
    data = (ROOT / source).read_bytes()
    digest = sha(data)
    if expected is not None and digest != expected:
        raise ValueError(f'fixture hash changed: {source}')
    return data, {'path': source.as_posix(), 'sha256': digest}


def activation_packet(raw, row, tag):
    values = OUTPUT.unpack_from(raw, row * OUTPUT.size)
    groups = quantize_groups(values)
    return row_packet(tag, bytes(value & 0xff for _, codes in groups for value in codes),
                      [scale for scale, _ in groups])


def prepare(out):
    origins, origins_source = read(ACTIVATIONS / 'INPUTS.json')
    nx, nx_source = read(NX_RESULTS)
    cpu, cpu_source = read(CPU_AUDIT / 'RESULT.json')
    rtl, rtl_source = read(RTL_FIXTURE / 'RESULT.json')
    origins, nx, cpu, rtl = map(json.loads, (origins, nx, cpu, rtl))
    output_files = {}
    cases = {}
    for index, (case_id, rtl_row, rows) in enumerate(CASES):
        activation_name, answer_name = f'{case_id}_ffn_norm-15.f32', f'{case_id}_down.f32'
        activation, input_ref = read(ACTIVATIONS / activation_name, origins['files_sha256'][activation_name])
        answers, answer_ref = read(CPU_AUDIT / answer_name, cpu['inputs'][answer_name]['sha256'])
        rtl_packet_name, rtl_reply_name = f'row{index}.bin', f'golden_reply{index}.bin'
        rtl_packet, rtl_input_ref = read(RTL_FIXTURE / rtl_packet_name, rtl['output_sha256'][rtl_packet_name])
        rtl_reply, rtl_output_ref = read(RTL_FIXTURE / rtl_reply_name, rtl['output_sha256'][rtl_reply_name])
        if activation_packet(activation, rtl_row, (0xffffffff + index) & 0xffffffff) != rtl_packet or (
            answers[rtl_row * OUTPUT.size:(rtl_row + 1) * OUTPUT.size] != rtl_reply[HEADER.size:-TRAILER.size]
        ):
            raise ValueError(f'CPU and RTL anchor rows differ: {case_id}')
        case, = (entry for entry in nx['policies']['forced_mmq']['cases'] if entry['case_id'] == case_id)
        arm, = (entry for entry in case['arms'] if entry['rows_moved_vs_baseline'] == 0)
        ids = arm['row_identity']
        captured_rows = cpu['inputs'][answer_name]['rows']
        if len(ids) != rows or len(set(ids)) != rows or not all(0 <= row < captured_rows for row in ids):
            raise ValueError(f'original replay row identity changed: {case_id}')
        if len(activation) != len(answers) or len(answers) != captured_rows * OUTPUT.size:
            raise ValueError(f'captured replay width changed: {case_id}')

        chunks = [struct.pack('<2I', BATCH_MAGIC, rows)]
        replies = []
        for slot, row in enumerate(ids):
            tag = (FIRST_TAG + slot) & 0xffffffff
            chunks.append(activation_packet(activation, row, tag))
            data = answers[row * OUTPUT.size:(row + 1) * OUTPUT.size]
            answer = HEADER.pack(RESPONSE_MAGIC, tag, ROW, OUTPUTS) + data + TRAILER.pack(0, 0)
            decode(answer, ROW, tag)
            replies.append(answer)
        output_files[f'{case_id}_batch.bin'] = b''.join(chunks)
        output_files[f'{case_id}_expected_reply.bin'] = b''.join(replies)
        cases[case_id] = {'selected_capture_rows': ids, 'reference_rows_exact_with_rtl': [rtl_row],
                          'activation': input_ref, 'expected_cpu_output': answer_ref,
                          'rtl_anchor': [rtl_input_ref, rtl_output_ref]}

    out.mkdir(parents=True)
    for name, data in output_files.items():
        (out / name).write_bytes(data)
    with (out / 'RESULT.json').open('x', encoding='utf-8') as file:
        json.dump({'status': 'LOCAL_LINK_REPLAY_FIXTURES_READY', 'cases': cases,
                   'evidence_manifests': [origins_source, nx_source, cpu_source, rtl_source],
                   'output_sha256': {name: sha(data) for name, data in output_files.items()},
                   'activation_encoding': 'CPU reconstruction of CUDA-style G32 from captured normalized rows',
                   'physical_trials': 0, 'native_cuda_D4_bytes_verified': False}, file, indent=2)
        file.write('\n')


def verify(directory, case_id, capture):
    manifest = json.loads((directory / 'RESULT.json').read_bytes())
    rows = manifest['cases'][case_id]['selected_capture_rows']
    name = f'{case_id}_expected_reply.bin'
    expected = (directory / name).read_bytes()
    if sha(expected) != manifest['output_sha256'][name]:
        raise ValueError('golden reply fingerprint mismatch')
    observed = capture.read_bytes()
    if len(observed) != len(expected) or len(observed) != len(rows) * ROW_REPLY_BYTES:
        raise ValueError('captured reply has the wrong frame length')
    cycles = []
    for slot, row in enumerate(rows):
        start = slot * ROW_REPLY_BYTES
        reply = observed[start:start + ROW_REPLY_BYTES]
        fields = decode(reply, ROW, (FIRST_TAG + slot) & 0xffffffff)
        if reply[:-4] != expected[start:start + ROW_REPLY_BYTES - 4]:
            raise ValueError(f'captured FP32 words differ at source row {row}')
        if not fields.service_cycles:
            raise ValueError(f'captured cycle counter is zero at source row {row}')
        cycles.append(fields.service_cycles)
    return {'case_id': case_id, 'observed_sha256': sha(observed), 'matching_fp32_words': len(rows) * OUTPUTS,
            'observed_row_cycles': cycles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--verify', metavar=('CASE_ID', 'CAPTURED_REPLY'), nargs=2)
    args = parser.parse_args()
    if args.verify:
        case_id, filename = args.verify
        print(json.dumps(verify(args.directory, case_id, Path(filename))))
    else:
        prepare(args.directory)


if __name__ == '__main__':
    main()
