import hashlib
import json
import math
from pathlib import Path
import struct
import sys


ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / 'reports/layer15_fpga_neuron_shard_r1'
ROWS = (0, 8, 32, 39)
PROJECTIONS = (('gate',80),('up',80),('down',8))


def f32(value):
    return struct.unpack('<f',struct.pack('<f',value))[0]


def quantize_groups(row):
    packed = []
    for i in range(0,len(row),32):
        group = row[i:i+32]
        largest = max(map(abs,group))
        if largest:
            inverse = f32(127.0/largest)
            ints = tuple(int(math.copysign(math.floor(abs(f32(x*inverse))+.5),x)) for x in group)
            scale = f32(1/inverse)
        else:
            ints = (0,)*32
            scale = 0.0
        packed.append((scale,ints))
    return packed


def split_weights(data,groups):
    fields = [struct.unpack_from('<e32b',data,offset) for offset in range(0,len(data),34)]
    return [fields[i:i+groups] for i in range(0,len(fields),groups)]


def dot(activation,weight):
    return sum(a*b for a,b in zip(activation,weight))


def nonlinear_input(activation,decoded):
    gate, up = [], []
    for part,output in (('gate',gate),('up',up)):
        for weights in decoded[part]:
            accum = 0.0
            for (xscale,x),(wscale,*w) in zip(activation,weights):
                term = f32(f32(xscale*wscale) * dot(x,w))
                accum = f32(accum+term)
            output.append(accum)
    hidden = [f32((a/(1+math.exp(-a)))*b) for a,b in zip(gate,up)]
    return quantize_groups(hidden)


def dump_hex(path,items,width):
    path.write_text(''.join(f'{item:0{width}x}\n' for item in items),encoding='ascii')


def build(out):
    capture_info = json.loads((CAPTURE/'INPUTS.json').read_text(encoding='utf-8'))
    inputs = {name:(CAPTURE/name).read_bytes() for name in capture_info['files_sha256']}
    assert all(hashlib.sha256(data).hexdigest()==capture_info['files_sha256'][name] for name,data in inputs.items())
    raw = {part:inputs[part+'_tail256.q8'] for part,_ in PROJECTIONS}
    decoded = {part:split_weights(raw[part],groups) for part,groups in PROJECTIONS}
    weight_words = []
    for part,groups in PROJECTIONS:
        for group in range(groups):
            word = b''.join(raw[part][(lane*groups+group)*34:(lane*groups+group+1)*34] for lane in range(4))
            weight_words.append(int.from_bytes(word,'little'))
    requests, results = [], []
    for case_id,name in enumerate(sorted(name for name in inputs if name.endswith('.f32'))):
        for row in ROWS:
            normalized = struct.unpack_from('<2560f',inputs[name],row*2560*4)
            activation = quantize_groups(normalized)
            swiglu = nonlinear_input(activation,decoded)
            offset = 0
            for part,groups in PROJECTIONS:
                for group,(scale,qs) in enumerate(swiglu if part=='down' else activation):
                    address = group+offset
                    tag = 0xa5000000 | (case_id<<20) | (row<<8) | address
                    info = (tag<<8)|address
                    scale_bits = int.from_bytes(struct.pack('<f',scale),'little')
                    inputs_bits = int.from_bytes(struct.pack('<32b',*qs),'little')
                    requests.append((info<<288)|(scale_bits<<256)|inputs_bits)
                    dot_bus = 0
                    for lane in range(4):
                        value = dot(qs,decoded[part][lane][group][1:])
                        dot_bus |= (value & ((1<<21)-1))<<(21*lane)
                    weight_scales = sum(((weight_words[address]>>(272*lane)) & 0xffff)<<(16*lane) for lane in range(4))
                    results.append((tag<<180)|(scale_bits<<148)|(weight_scales<<84)|dot_bus)
                offset += groups
    assert len(requests)==len(results)==1344 and len(weight_words)==168
    dump_hex(out/'weights.hex',weight_words,272)
    dump_hex(out/'requests.hex',requests,82)
    dump_hex(out/'gold.hex',results,53)
    (out/'FIXTURE.json').write_text(json.dumps({'groups':len(requests), 'lanes':4, 'integer_dots':len(results)*4,
        'source_model_sha256':capture_info['model_sha256'],'source_files_sha256':capture_info['files_sha256'],
        'activation_q8': 'CPU FP32 formulation of the CUDA-style G32 quantizer; direct CUDA byte identity is pending',
        'down_activation': 'CPU-derived from the original gate/up shard and captured inputs; not a CUDA capture',
        'official_QA':False,'synthetic_corner_test_in_testbench':True},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    build(Path(sys.argv[1]))
