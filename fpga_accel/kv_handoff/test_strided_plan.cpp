#include "bulk_plan.h"
#include <cstdio>

static void require(bool value) {
    if (!value) throw std::runtime_error("strided CPU check failed");
}

int main() {
    try {
        std::vector<uint8_t> device(96, 0xEE);
        for (size_t i = 0; i < device.size(); ++i) device[i] = static_cast<uint8_t>(i + 1);
        const uint8_t magic[] = {7, 8, 9};
        rbkv::bulk_plan fetch;
        fetch.write(magic, 3);
        std::vector<uint8_t> expected(magic, magic + 3);
        for (size_t i = 0; i < 4; ++i) {
            fetch.tensor(device.data(), 5 + i * 20, 3, device.size());
            expected.insert(expected.end(), device.begin() + 5 + i * 20, device.begin() + 8 + i * 20);
        }
        size_t calls = 0;
        const auto read = fetch.execute_strided([&](const void *key, size_t offset, size_t size, size_t rows,
                                                    size_t tensor_stride, size_t host_stride, void *out) {
            ++calls;
            for (size_t i = 0; i < rows; ++i) {
                std::memcpy(static_cast<uint8_t *>(out) + i * host_stride,
                            static_cast<const uint8_t *>(key) + offset + i * tensor_stride, size);
            }
        });
        require(fetch.bytes() == expected);
        require(calls == 1 && read.fetch_calls == 1 && read.tensor_requests == 4);
        require(read.fetched_bytes == 12 && read.logical_tensor_bytes == 12);
        std::vector<uint8_t> destination(96, 0xAA);
        rbkv::bulk_plan restore;
        restore.write(magic, 3);
        for (size_t i = 0; i < 4; ++i) restore.tensor_from_bytes(destination.data(), 5 + i * 20, 3, destination.size(), expected.data() + 3 + i * 3);
        const auto written = restore.execute_strided([&](const void *key, size_t offset, size_t size, size_t rows,
                                                        size_t tensor_stride, size_t host_stride, void *in) {
            for (size_t i = 0; i < rows; ++i) {
                std::memcpy(const_cast<uint8_t *>(static_cast<const uint8_t *>(key)) + offset + i * tensor_stride,
                            static_cast<const uint8_t *>(in) + i * host_stride, size);
            }
        });
        require(written.fetch_calls == 1 && written.fetched_bytes == 12);
        for (size_t i = 0; i < destination.size(); ++i) {
            const bool touched = i >= 5 && (i - 5) / 20 < 4 && (i - 5) % 20 < 3;
            require(destination[i] == (touched ? device[i] : 0xAA));
        }
        rbkv::bulk_plan irregular;
        irregular.tensor(device.data(), 1, 2, device.size());
        irregular.tensor(device.data(), 8, 2, device.size());
        irregular.tensor(device.data(), 29, 2, device.size());
        const auto fallback = irregular.execute_strided([](const void *key, size_t offset, size_t size, size_t rows,
                                                            size_t, size_t, void *out) {
            require(rows == 1);
            std::memcpy(out, static_cast<const uint8_t *>(key) + offset, size);
        });
        require(fallback.fetch_calls == 3 && fallback.fetched_bytes == 6);
        require(irregular.bytes()[4] == device[29]);
        rbkv::bulk_plan decreasing;
        decreasing.tensor(device.data(), 5, 2, device.size());
        decreasing.tensor(device.data(), 1, 2, device.size());
        const auto reversed = decreasing.execute_strided([](const void *, size_t, size_t, size_t rows, size_t, size_t, void *) { require(rows == 1); });
        require(reversed.fetch_calls == 2);
        rbkv::bulk_plan empty;
        require(empty.execute_strided([](const void *, size_t, size_t, size_t, size_t, size_t, void *) { throw std::runtime_error("unexpected"); }).fetch_calls == 0);
        std::puts("CPU_STRIDED_PLAN_CHECKS 10 PASS");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
