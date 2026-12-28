#include "lossless_reply.hpp"

#include <array>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    using namespace shard_wire;
    if (argc != 3) return 2;
    try {
        const auto batches = [](const std::string &path) {
            std::ifstream in(path);
            if (!in) throw std::runtime_error("missing reply test stream");
            std::vector<Bytes> frames(1);
            uint64_t word = 0;
            while (in >> std::hex >> word) {
                auto &buf = frames.back();
                buf.resize(buf.size()+4);
                write32(buf.data()+buf.size()-4, uint32_t(word));
                if (word >> 32) frames.emplace_back();
            }
            if (!in.eof() || !frames.back().empty()) throw std::runtime_error("invalid reply test stream");
            frames.pop_back();
            return frames;
        };
        const auto raw = batches(argv[1]), packed = batches(argv[2]);
        if (raw.size() != 6 || packed.size() != 6 || raw[0] != packed[0] ||
            shard_lossless::expand(packed[1], 2, 0xffffffff) != raw[1] ||
            shard_lossless::expand(packed[4], 1, 0xffffffff) != raw[4] ||
            shard_lossless::fp32_payload(packed[1], 2, 0xffffffff) != exact_fp32_payload(raw[1], 2, 0xffffffff) ||
            shard_lossless::fp32_payload(packed[4], 1, 0xffffffff) != exact_fp32_payload(raw[4], 1, 0xffffffff)) {
            throw std::runtime_error("packed reply did not round-trip its bits");
        }
        unsigned rejected = 0;
        auto bad_tag = packed[1], bad_tile = packed[1], late_status = packed[1], extra = packed[1];
        write32(bad_tag.data()+4, 0x12345678u);
        write32(bad_tile.data()+16, (read32(bad_tile.data()+16) & 0xffff00ffu) | 0x100u);
        write32(late_status.data() + late_status.size() - trailer_bytes, 2);
        extra.resize(extra.size() + 4);
        const std::array<const Bytes *, 7> invalid = {&packed[2], &packed[3], &packed[5], &bad_tag, &bad_tile, &late_status, &extra};
        for (const auto *failure : invalid) {
            try { shard_lossless::fp32_payload(*failure, 2, 0xffffffff); }
            catch (const std::exception &) { ++rejected; }
        }
        if (rejected != invalid.size()) throw std::runtime_error("failed packed response accepted");
        std::cout << "LOSSLESS_CPP_PAYLOAD_PASS real_values=5120 fallback_values=2560 rejected=7\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
