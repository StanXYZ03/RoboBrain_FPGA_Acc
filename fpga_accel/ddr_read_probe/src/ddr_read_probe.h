#pragma once
#include <ap_int.h>

constexpr unsigned PROBE_MAX_WORDS = 131072;
constexpr unsigned PROBE_OUTPUT_WORDS = 8;
using probe_word = ap_uint<256>;

extern "C" int ddr_read_probe(const probe_word *p0, const probe_word *p1, const probe_word *p2,
                               const probe_word *p3, const probe_word *p4, const probe_word *p5,
                               probe_word *output, unsigned words, unsigned active_ports);
