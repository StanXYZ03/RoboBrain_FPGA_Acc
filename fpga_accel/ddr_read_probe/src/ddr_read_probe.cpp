#include "ddr_read_probe.h"

namespace {

template<int Port>
void read_port(const probe_word *input, unsigned count, probe_word &checksum) {
#pragma HLS INLINE off
    probe_word value = 0;
    for (unsigned index = 0; index < count; ++index) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=0 max=131072 avg=4096
        value ^= input[index];
    }
    checksum = value;
}

void store_result(probe_word *output, unsigned words, unsigned ports,
                  probe_word c0, probe_word c1, probe_word c2, probe_word c3, probe_word c4, probe_word c5) {
#pragma HLS INLINE off
    probe_word header = 0;
    header.range(31, 0) = 0x52504252;
    header.range(63, 32) = words;
    header.range(95, 64) = ports;
    header.range(127, 96) = 256;
    header.range(191, 128) = static_cast<unsigned long long>(words) * ports * 32;
    probe_word counts = 0;
    for (unsigned port = 0; port < 6; ++port) {
#pragma HLS UNROLL
        counts.range(port * 32 + 31, port * 32) = port < ports ? words : 0;
    }
    output[0] = header;
    output[1] = c0;
    output[2] = c1;
    output[3] = c2;
    output[4] = c3;
    output[5] = c4;
    output[6] = c5;
    output[7] = counts;
}

void read_all(const probe_word *p0, const probe_word *p1, const probe_word *p2,
              const probe_word *p3, const probe_word *p4, const probe_word *p5,
              probe_word *output, unsigned words, unsigned ports,
              unsigned n0, unsigned n1, unsigned n2, unsigned n3, unsigned n4, unsigned n5) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    probe_word c0, c1, c2, c3, c4, c5;
    read_port<0>(p0, n0, c0);
    read_port<1>(p1, n1, c1);
    read_port<2>(p2, n2, c2);
    read_port<3>(p3, n3, c3);
    read_port<4>(p4, n4, c4);
    read_port<5>(p5, n5, c5);
    store_result(output, words, ports, c0, c1, c2, c3, c4, c5);
}

} // namespace

extern "C" int ddr_read_probe(const probe_word *p0, const probe_word *p1, const probe_word *p2,
                               const probe_word *p3, const probe_word *p4, const probe_word *p5,
                               probe_word *output, unsigned words, unsigned active_ports) {
#pragma HLS INTERFACE m_axi port=p0 offset=slave bundle=gmem_p0 depth=1024 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=p1 offset=slave bundle=gmem_p1 depth=1024 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=p2 offset=slave bundle=gmem_p2 depth=1024 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=p3 offset=slave bundle=gmem_p3 depth=1024 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=p4 offset=slave bundle=gmem_p4 depth=1024 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=p5 offset=slave bundle=gmem_p5 depth=1024 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem_io depth=8 max_write_burst_length=16 num_write_outstanding=2
#pragma HLS INTERFACE s_axilite port=p0 bundle=control
#pragma HLS INTERFACE s_axilite port=p1 bundle=control
#pragma HLS INTERFACE s_axilite port=p2 bundle=control
#pragma HLS INTERFACE s_axilite port=p3 bundle=control
#pragma HLS INTERFACE s_axilite port=p4 bundle=control
#pragma HLS INTERFACE s_axilite port=p5 bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=words bundle=control
#pragma HLS INTERFACE s_axilite port=active_ports bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if (words == 0 || words > PROBE_MAX_WORDS) return -1;
    if (active_ports != 1 && active_ports != 2 && active_ports != 4 && active_ports != 6) return -2;
    const unsigned n0 = words;
    const unsigned n1 = active_ports >= 2 ? words : 0;
    const unsigned n2 = active_ports >= 3 ? words : 0;
    const unsigned n3 = active_ports >= 4 ? words : 0;
    const unsigned n4 = active_ports >= 5 ? words : 0;
    const unsigned n5 = active_ports >= 6 ? words : 0;
    read_all(p0, p1, p2, p3, p4, p5, output, words, active_ports, n0, n1, n2, n3, n4, n5);
    return 0;
}
