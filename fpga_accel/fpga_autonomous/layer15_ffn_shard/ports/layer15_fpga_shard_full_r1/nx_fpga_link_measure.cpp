// Measures a real board transaction from NX. Complete-model comparison is a separate caller.
#include "linux_shard_link.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
    using namespace shard_wire;
    using shard_link::Clock;
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: nx_fpga_link_measure BOARD_IPV4 PORT BATCH_REQUEST REPLY [CHUNK_ROWS]\n";
        return 2;
    }
    try {
        size_t used = 0;
        const auto port = std::stoul(argv[2], &used);
        if (port > 65535 || used != std::strlen(argv[2])) throw std::runtime_error("invalid board port");
        const auto address = shard_link::ipv4(argv[1], uint16_t(port));
        const size_t chunk_rows = argc == 6 ? std::stoul(argv[5], &used) : 0;
        if (argc == 6 && (!chunk_rows || chunk_rows > max_batch_rows || used != std::strlen(argv[5]))) {
            throw std::runtime_error("invalid chunk row count");
        }
        std::ifstream file(argv[3], std::ios::binary | std::ios::ate);
        const auto count = file.tellg();
        if (count < 8 || uint64_t(count) > shard_link::request_limit) throw std::runtime_error("invalid request size");
        Bytes request_packet(size_t(count), 0);
        file.seekg(0);
        if (!file.read(reinterpret_cast<char *>(request_packet.data()), request_packet.size())) {
            throw std::runtime_error("request read error");
        }
        const size_t rows = validate_batch(request_packet);
        const auto start = Clock::now();
        auto socket = shard_link::connect_to(address, std::chrono::seconds(3));
        const auto connected = Clock::now();
        const auto timeout = std::chrono::seconds(2);
        auto reply = chunk_rows ? shard_link::pipelined_roundtrip(socket.fd(), request_packet, chunk_rows, timeout) :
                                 shard_link::roundtrip(socket.fd(), request_packet, timeout);
        const auto received = Clock::now();
        if (reply.size() != rows * row_reply_bytes) throw std::runtime_error("unexpected reply byte count");
        std::vector<uint32_t> board_cycles;
        for (size_t row = 0; row < rows; ++row) {
            const auto *request = request_packet.data() + 8 + row * row_request_bytes;
            board_cycles.push_back(validate_reply(reply.data() + row * row_reply_bytes, row_reply_bytes, row_op, read32(request + 8)));
        }
        const auto verified = Clock::now();
        std::ofstream file_out(argv[4], std::ios::binary);
        file_out.write(reinterpret_cast<const char *>(reply.data()), reply.size());
        file_out.close();
        if (!file_out) throw std::runtime_error("response output write failed");
        const size_t chunks = chunk_rows ? (rows + chunk_rows - 1) / chunk_rows : 1;
        const size_t envelope = chunk_rows ? shard_pipeline::envelope_bytes + 4 : 0;
        std::cout << std::setprecision(12) << "rows " << rows << '\n'
                  << "chunks " << chunks << '\n'
                  << "request_bytes " << rows * row_request_bytes + chunks * 12 + envelope << '\n'
                  << "response_bytes " << reply.size() + chunks * 4 << '\n'
                  << "connect_ms " << std::chrono::duration<double, std::milli>(connected - start).count() << '\n'
                  << "fpga_path_ms " << std::chrono::duration<double, std::milli>(received - connected).count() << '\n'
                  << "fpga_path_and_validation_ms " << std::chrono::duration<double, std::milli>(verified - connected).count() << '\n'
                  << "board_core_cycles";
        for (uint32_t cycles : board_cycles) std::cout << ' ' << cycles;
        std::cout << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
