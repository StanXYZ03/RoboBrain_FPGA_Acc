#include "ddr_read_probe.h"
#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

static void require(bool value) {
    if (!value) throw std::runtime_error("DDR probe functional mismatch");
}

int main() {
    try {
        std::array<std::vector<probe_word>, 6> memory;
        unsigned long long random = 0x726F626F62726169ULL;
        for (unsigned port = 0; port < 6; ++port) {
            memory[port].resize(1024);
            for (unsigned index = 0; index < 1024; ++index) {
                probe_word value = 0;
                for (unsigned lane = 0; lane < 4; ++lane) {
                    random ^= random << 13;
                    random ^= random >> 7;
                    random ^= random << 17;
                    value.range(lane * 64 + 63, lane * 64) = random;
                }
                memory[port][index] = value;
            }
        }
        std::ofstream records("functional_cases.csv");
        records << "case_id,words,active_ports,return_code,passed\n";
        unsigned cases = 0;
        auto test = [&](unsigned words, unsigned ports, int expected_code) {
            probe_word output[PROBE_OUTPUT_WORDS];
            for (auto &value : output) value = 0xDEADBEEF;
            const int result = ddr_read_probe(memory[0].data(), memory[1].data(), memory[2].data(),
                                              memory[3].data(), memory[4].data(), memory[5].data(),
                                              output, words, ports);
            require(result == expected_code);
            if (!result) {
                require(output[0].range(31, 0).to_uint() == 0x52504252);
                require(output[0].range(63, 32).to_uint() == words);
                require(output[0].range(95, 64).to_uint() == ports);
                require(output[0].range(127, 96).to_uint() == 256);
                require(output[0].range(191, 128).to_uint64() == static_cast<unsigned long long>(words) * ports * 32);
                for (unsigned port = 0; port < 6; ++port) {
                    probe_word checksum = 0;
                    if (port < ports) for (unsigned index = 0; index < words; ++index) checksum ^= memory[port][index];
                    require(output[port + 1] == checksum);
                    require(output[7].range(port * 32 + 31, port * 32).to_uint() == (port < ports ? words : 0));
                }
            } else {
                for (const auto &value : output) require(value == 0xDEADBEEF);
            }
            records << cases++ << ',' << words << ',' << ports << ',' << result << ",1\n";
            records.flush();
        };
        for (unsigned ports : {1u, 2u, 4u, 6u}) {
            for (unsigned words : {1u, 15u, 16u, 17u, 63u, 64u, 65u, 127u, 129u, 257u}) test(words, ports, 0);
        }
        test(0, 1, -1);
        test(PROBE_MAX_WORDS + 1, 6, -1);
        for (unsigned ports : {0u, 3u, 5u, 7u, 0xFFFFFFFFu}) test(1, ports, -2);
        require(cases == 47);
        std::printf("DDR_PROBE_FUNCTIONAL_CASES %u PASS\n", cases);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
