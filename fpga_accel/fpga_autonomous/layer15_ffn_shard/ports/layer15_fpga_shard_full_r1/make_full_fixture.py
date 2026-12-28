import hashlib
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'layer15_fpga_neuron_shard_r1'))
from make_fixture import CAPTURE, dot, dump_hex, f32, quantize_groups, split_weights
from shard_wire import HEADER, d4_row_packet


def project(grouped, weights):
    outputs = []
    for row in weights:
        value = 0.0
        for (sx, x), (sw, *w) in zip(grouped, row):
            value = f32(value + f32(f32(sx * sw) * dot(x, w)))
        outputs.append(value)
    return outputs


def f32s_bits(values):
    return int.from_bytes(struct.pack(f'<{len(values)}f', *values), 'little')


def groups_bits(grouped):
    return [int.from_bytes(struct.pack('<32bf', *values, scale), 'little') for scale, values in grouped]


def make(path, lanes, native_d4=None):
    manifest = json.loads((CAPTURE / 'INPUTS.json').read_text(encoding='utf-8'))
    source = {name: (CAPTURE / name).read_bytes() for name in manifest['files_sha256']}
    assert all(hashlib.sha256(data).hexdigest() == manifest['files_sha256'][name] for name, data in source.items())
    matrices = [('gate', 256, 80), ('up', 256, 80), ('down', 2560, 8)]
    parsed = {}
    packed_weights = []
    for part, outputs, groups in matrices:
        raw = source[part + '_tail256.q8']
        parsed[part] = split_weights(raw, groups)
        for tile in range(0, outputs, lanes):
            for group in range(groups):
                line = b''.join(raw[((o * groups) + group) * 34:((o * groups) + group + 1) * 34]
                                for o in range(tile, tile + lanes))
                packed_weights.append(int.from_bytes(line, 'little'))
    dump_hex(path / 'weights.hex', packed_weights, lanes * 68)

    table = [round((1 / (1 + math.exp(-i / 256))) * 2**24) for i in range(4097)]
    dump_hex(path / 'sigmoid_q24.hex', table, 7)
    input_records, gates, ups, nonlinear, down_outputs = [], [], [], [], []
    fixture_cases = []
    cases = (('vsr-zs-train-2930', 0), ('vsr-zs-train-3344', 39))
    if native_d4 is not None and len(native_d4) != len(cases):
        raise ValueError('one contiguous D4 row is required per captured case')
    for index, (cid, row_no) in enumerate(cases):
        original = struct.unpack_from('<2560f', source[cid + '_ffn_norm-15.f32'], row_no*2560*4)
        cpu_groups = quantize_groups(original)
        d4_provenance = None
        if native_d4 is None:
            act = cpu_groups
        else:
            raw = native_d4[index].read_bytes()
            record = d4_row_packet(0, raw)[HEADER.size:]
            act = [(scale, tuple(codes)) for scale, *codes in struct.iter_unpack('<f32b', record)]
            d4_provenance = {'path': str(native_d4[index]), 'sha256': hashlib.sha256(raw).hexdigest(),
                             'code_differences_from_cpu': sum(a != b for (_, x), (_, y) in zip(act, cpu_groups)
                                                             for a, b in zip(x, y)),
                             'group_scale_differences_from_cpu': sum(a[0] != b[0] for a, b in zip(act, cpu_groups))}
        input_records.extend(groups_bits(act))
        gate, up = [project(act, parsed[part]) for part in ('gate', 'up')]
        gates.append(f32s_bits(gate))
        ups.append(f32s_bits(up))
        approximate, reference = [], []
        for g, u in zip(gate, up):
            magnitude = abs(g)
            if magnitude >= 16:
                pos = 1 << 24
            else:
                index, frac = divmod(int(magnitude * 2**20), 4096)
                pos = table[index] + ((table[index + 1] - table[index]) * frac + 2048) // 4096
            prob = 2**24 - pos if g < 0 else pos
            approximate.append(f32(f32(g * (prob / 2**24)) * u))
            reference.append(f32(f32(g / (1 + math.exp(-g))) * u))
        q = quantize_groups(approximate)
        nonlinear.extend(groups_bits(q))
        observed = project(q, parsed['down'])
        precise = project(quantize_groups(reference), parsed['down'])
        error = [float(a) - float(b) for a, b in zip(observed, precise)]
        for index in range(0, len(observed), lanes):
            down_outputs.append(f32s_bits(observed[index:index + lanes]))
        fixture_cases.append({'source_case_id':cid, 'row':row_no, 'provided_d4':d4_provenance, 'down_relative_l2_vs_double_exp':
            math.sqrt(sum(e*e for e in error)/sum(y*y for y in precise)),
            'down_max_abs_vs_double_exp':max(map(abs,error))})
    dump_hex(path / 'input_g32.hex', input_records, 72)
    dump_hex(path / 'gate_gold.hex', gates, 2048)
    dump_hex(path / 'up_gold.hex', ups, 2048)
    dump_hex(path / 'quant_gold.hex', nonlinear, 72)
    dump_hex(path / 'down_gold.hex', down_outputs, lanes * 8)
    info={'lanes':lanes,'resident_words':len(packed_weights),'resident_bytes':len(packed_weights)*lanes*34,
          'shape':{'input_cols':2560,'shard_channels':256,'down_output_cols':2560},'cases':fixture_cases,
          'source_weights_sha256':manifest['model_sha256'],'source_files_sha256':manifest['files_sha256'],
          'activation_scope':('supplied contiguous D4 binary, capture provenance must be checked separately' if native_d4 else
                              'G32 integer values and f32 scales reconstructed from raw activations by the CUDA-style quantizer'),
          'comparison_scope':'full FPGA shard CPU scalar reference with the same binary32 accumulation order'}
    (path / 'FIXTURE.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    return info
