// ZCU102 PS Linux smoke client. The driver exports exclusive DMA registers and
// a reserved, CPU-normal, DMA-visible uncached buffer with the names below.
#include "shard_dma.hpp"
#include "linux_shard_link.hpp"
#include "shard_board_pipeline.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>

#include <fstream>
#include <iostream>
#include <string>

namespace {
using namespace shard_wire;
using Clock = std::chrono::steady_clock;
constexpr uint64_t register_address = 0xA0000000;
constexpr uint64_t ddr_low_limit = 0x7FF00000;
constexpr size_t register_size = 4096;
constexpr size_t tx_bytes = (weight_bytes + header_bytes + 4095) & ~size_t(4095);
constexpr size_t rx_bytes = (max_batch_rows * row_reply_bytes + 4095) & ~size_t(4095);

struct Fd {
    explicit Fd(const std::string &path) : value(open(path.c_str(), O_RDWR | O_CLOEXEC | O_SYNC)) {
        if (value < 0) throw std::runtime_error("cannot open published shard UIO device");
    }
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
    ~Fd() { close(value); }
    int value;
};

struct Map {
    Map(int fd, size_t size, off_t offset) : size(size), value(mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset)) {
        if (value == MAP_FAILED) throw std::runtime_error("cannot map shard UIO region");
    }
    Map(const Map &) = delete;
    Map &operator=(const Map &) = delete;
    ~Map() { munmap(value, size); }
    size_t size;
    void *value;
};

std::string field(const std::string &file) {
    std::ifstream in(file);
    std::string value;
    if (!(in >> value)) throw std::runtime_error("missing board device attribute: " + file);
    return value;
}

uint64_t number(const std::string &file) {
    const auto value = field(file);
    size_t end = 0;
    const auto parsed = std::stoull(value, &end, 0);
    if (end != value.size()) throw std::runtime_error("invalid board device numeric attribute");
    return parsed;
}

std::string sysfs(const std::string &device) {
    const std::string prefix = "/dev/uio";
    if (device.compare(0, prefix.size(), prefix) != 0 || device.size() == prefix.size() ||
        device.find_first_not_of("0123456789", prefix.size()) != std::string::npos) {
        throw std::runtime_error("expected a published /dev/uioN device");
    }
    return "/sys/class/uio/" + device.substr(5) + '/';
}

void io_barrier() noexcept {
#if defined(__aarch64__)
    asm volatile("dmb osh" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

struct BoardIo {
    volatile uint32_t *registers;
    uint32_t read(unsigned offset) const {
        const uint32_t value = registers[offset / 4];
        io_barrier();
        return value;
    }
    void write(unsigned offset, uint32_t value) const {
        io_barrier();
        registers[offset / 4] = value;
    }
    void prepare_input(shard_dma::Buffer, size_t) const { io_barrier(); }
    void prepare_output(shard_dma::Buffer, size_t) const { io_barrier(); }
    void finish_output(shard_dma::Buffer, size_t) const { io_barrier(); }
    void poll_pause() const noexcept {}
};

Bytes input(const std::string &name, size_t limit) {
    std::ifstream in(name, std::ios::binary | std::ios::ate);
    const auto bytes = in.tellg();
    if (bytes < 0 || uint64_t(bytes) > limit) throw std::runtime_error("unexpected DMA input file length");
    Bytes result(size_t(bytes), 0);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(result.data()), result.size())) throw std::runtime_error("DMA input read");
    return result;
}

Bytes exchange_batch(shard_dma::Engine<BoardIo> &engine, const Bytes &batch) {
    const size_t rows = validate_batch(batch);
    const auto start = Clock::now();
    auto reply = engine.exchange(batch, rows * row_reply_bytes, std::chrono::milliseconds(300));
    const auto arrived = Clock::now();
    if (reply.size() != rows * row_reply_bytes) throw std::runtime_error("FPGA aborted the batch");
    for (size_t row = 0; row < rows; ++row) {
        const auto *request = batch.data() + 8 + row * row_request_bytes;
        validate_reply(reply.data() + row * row_reply_bytes, row_reply_bytes, row_op, read32(request + 8));
    }
    std::clog << "board_dma_software_roundtrip_ns "
              << std::chrono::duration_cast<std::chrono::nanoseconds>(arrived - start).count() << '\n';
    return reply;
}

void serve(shard_dma::Engine<BoardIo> &engine, std::istream &in, std::ostream &out) {
    // One little-endian 32-bit length, followed by the complete request or reply.
    // EOF between requests ends the session. A partial or failed request closes it.
    uint8_t length[4];
    while (in.read(reinterpret_cast<char *>(length), sizeof(length))) {
        const size_t bytes = read32(length);
        if (bytes < 8 || bytes > 8 + max_batch_rows * row_request_bytes) throw std::runtime_error("invalid transport length");
        Bytes packet(bytes);
        if (!in.read(reinterpret_cast<char *>(packet.data()), packet.size())) throw std::runtime_error("transport request truncated");
        const auto response = exchange_batch(engine, packet);
        write32(length, uint32_t(response.size()));
        out.write(reinterpret_cast<const char *>(length), sizeof(length));
        out.write(reinterpret_cast<const char *>(response.data()), response.size());
        out.flush();
        if (!out) throw std::runtime_error("transport reply write failed");
    }
    if (!in.eof() || in.gcount() != 0) throw std::runtime_error("transport length truncated");
}

void serve_pipelined(int fd, shard_dma::Engine<BoardIo> &dma) {
    Bytes envelope;
    while (shard_link::receive(fd, envelope, shard_pipeline::envelope_bytes, Clock::now() + std::chrono::minutes(2))) {
        const auto deadline = Clock::now() + std::chrono::seconds(2);
        const auto receive_request = [&]() {
            Bytes packet;
            if (!shard_link::receive(fd, packet, shard_link::request_limit, deadline)) {
                throw std::runtime_error("peer closed a partial link pipeline");
            }
            return packet;
        };
        const auto send_reply = [&](const Bytes &reply) { shard_link::send(fd, reply, shard_link::reply_limit, deadline); };
        shard_board_pipeline::serve(envelope, receive_request, [&](const Bytes &req) { return exchange_batch(dma, req); }, send_reply);
    }
}
} // namespace

int main(int argc, char **argv) {
    const bool streaming = argc == 4 && std::string(argv[3]) == "--stdio";
    const bool pipelined = argc == 6 && std::string(argv[3]) == "--listen-pipelined";
    const bool listening = pipelined || (argc == 6 && std::string(argv[3]) == "--listen");
    if (!streaming && !listening && argc != 5) {
        std::cerr << "usage: zcu102_shard_exchange /dev/uioN LOAD_OR_DASH BATCH_REQUEST REPLY\n"
                     "   or: zcu102_shard_exchange /dev/uioN LOAD_OR_DASH --stdio\n"
                     "   or: zcu102_shard_exchange /dev/uioN LOAD_OR_DASH --listen BOARD_IPV4 PORT\n"
                     "   or: zcu102_shard_exchange /dev/uioN LOAD_OR_DASH --listen-pipelined BOARD_IPV4 PORT\n";
        return 2;
    }
    try {
        sockaddr_in endpoint{};
        if (listening) {
            size_t consumed = 0;
            const auto port = std::stoul(argv[5], &consumed);
            if (port > 65535 || consumed != std::strlen(argv[5])) throw std::runtime_error("invalid listen port");
            endpoint = shard_link::ipv4(argv[4], uint16_t(port));
        }
        const auto batch = (streaming || listening) ? Bytes{} : input(argv[3], shard_link::request_limit);
        if (!streaming && !listening) validate_batch(batch);
        const auto read_load_started = Clock::now();
        auto load = std::string(argv[2]) == "-" ? Bytes{} : input(argv[2], tx_bytes);
        const auto read_load_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - read_load_started);
        if (std::string(argv[2]) != "-" && (load.size() != header_bytes + weight_bytes ||
            read32(load.data()) != request_magic || read32(load.data() + 4) != load_op ||
            read32(load.data() + 12) != weight_bytes / 4)) throw std::runtime_error("invalid cold load frame");

        const auto uio = sysfs(argv[1]);
        const auto registers = uio + "maps/map0/";
        const auto buffers = uio + "maps/map1/";
        if (field(uio + "name") != "robobrain-layer15-shard" || number(registers + "addr") != register_address ||
            number(registers + "offset") != 0 || number(registers + "size") < register_size ||
            field(buffers + "name") != "robobrain-dma-reserved-uncached" || number(buffers + "offset") != 0 ||
            number(buffers + "size") < tx_bytes + rx_bytes) throw std::runtime_error("wrong AXI DMA device or buffer map");
        const uint64_t buffer_bus = number(buffers + "addr");
        if (buffer_bus >= ddr_low_limit || tx_bytes + rx_bytes > ddr_low_limit - buffer_bus) {
            throw std::runtime_error("buffers lie outside the validated DDR aperture");
        }
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0) throw std::runtime_error("cannot determine UIO page size");
        Fd handle(argv[1]);
        if (flock(handle.value, LOCK_EX | LOCK_NB)) throw std::runtime_error("DMA is already owned");
        Map control(handle.value, register_size, 0);
        Map memory(handle.value, tx_bytes + rx_bytes, page);
        BoardIo io{static_cast<volatile uint32_t *>(control.value)};
        auto *base = static_cast<uint8_t *>(memory.value);
        shard_dma::Engine<BoardIo> dma(io, {base, buffer_bus, tx_bytes}, {base + tx_bytes, buffer_bus + tx_bytes, rx_bytes});
        if (!load.empty()) {
            std::clog << "cold_file_read_ns " << read_load_ns.count() << '\n';
            const auto start = Clock::now();
            auto response = dma.exchange(load, header_bytes + trailer_bytes, std::chrono::seconds(2));
            validate_reply(response.data(), response.size(), load_op, read32(load.data() + 8));
            std::clog << "cold_load_ns " << std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count() << '\n';
        }
        if (streaming) {
            std::ios::sync_with_stdio(false);
            std::cin.tie(nullptr);
            serve(dma, std::cin, std::cout);
            return 0;
        }
        if (listening) {
            auto peer = shard_link::accept_on(endpoint, std::chrono::minutes(2));
            if (pipelined) {
                serve_pipelined(peer.fd(), dma);
                return 0;
            }
            Bytes packet;
            while (shard_link::receive(peer.fd(), packet, shard_link::request_limit, Clock::now() + std::chrono::minutes(2))) {
                const auto response = exchange_batch(dma, packet);
                shard_link::send(peer.fd(), response, shard_link::reply_limit, Clock::now() + std::chrono::seconds(1));
            }
            return 0;
        }
        const auto response = exchange_batch(dma, batch);
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char *>(response.data()), response.size());
        output.close();
        if (!output) throw std::runtime_error("DMA response file write");
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
