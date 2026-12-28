#include "lossless_reply.hpp"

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
        if (raw.size() != 5 || packed.size() != 5 || raw[0] != packed[0] ||
            shard_lossless::expand(packed[1], 2, 0xffffffff) != raw[1] ||
            shard_lossless::expand(packed[4], 1, 0xffffffff) != raw[4]) {
            throw std::runtime_error("packed reply did not round-trip its bits");
        }
        unsigned rejected = 0;
        auto bad_tag = packed[1], bad_tile = packed[1];
        write32(bad_tag.data()+4, 0x12345678u);
        write32(bad_tile.data()+16, (read32(bad_tile.data()+16) & 0xffff00ffu) | 0x100u);
        for (const auto *failure : {&packed[2], &packed[3], static_cast<const Bytes *>(&bad_tag), static_cast<const Bytes *>(&bad_tile)}) {
            try { shard_lossless::expand(*failure, 2, 0xffffffff); }
            catch (const std::runtime_error &) { ++rejected; }
        }
        if (rejected != 4) throw std::runtime_error("failed packed response accepted");
        std::cout << "LOSSLESS_CPP_REPLAY_PASS real_values=5120 fallback_values=2560 rejected=4\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
