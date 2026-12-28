#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace rbkv {

// Capture the existing serializer's writes, coalesce source reads, retain byte order.
class bulk_plan {
public:
    static constexpr size_t limit = 128u << 20;
    struct counters {
        size_t tensor_requests = 0;
        size_t fetch_calls = 0;
        size_t fetched_bytes = 0;
        size_t logical_tensor_bytes = 0;
    };

    void write(const void *source, size_t size) {
        const size_t destination = append(size);
        if (size) std::memcpy(output.data() + destination, source, size);
    }

    void tensor(const void *key, size_t offset, size_t size, size_t capacity) {
        if (!key || offset > capacity || size > capacity - offset) {
            throw std::runtime_error("tensor read outside storage");
        }
        const size_t destination = append(size);
        if (!size) return;
        auto found = index.find(key);
        if (found == index.end()) {
            index[key] = groups.size();
            groups.push_back({key, offset, offset + size, {}});
            found = index.find(key);
        }
        auto &group = groups[found->second];
        group.begin = std::min(group.begin, offset);
        group.end = std::max(group.end, offset + size);
        group.requests.push_back({offset, size, destination});
    }

    template<class Fetch>
    counters execute(Fetch fetch) {
        counters count;
        size_t budget = 0;
        for (const auto &group : groups) {
            const size_t bytes = group.end - group.begin;
            if (bytes > limit - budget) throw std::runtime_error("bulk read exceeds byte budget");
            budget += bytes;
        }
        for (const auto &group : groups) {
            std::vector<uint8_t> buffer(group.end - group.begin);
            fetch(group.key, group.begin, buffer.size(), buffer.data());
            ++count.fetch_calls;
            count.fetched_bytes += buffer.size();
            for (const auto &request : group.requests) {
                std::memcpy(output.data() + request.destination,
                            buffer.data() + request.offset - group.begin, request.size);
                ++count.tensor_requests;
                count.logical_tensor_bytes += request.size;
            }
        }
        return count;
    }

    const std::vector<uint8_t> &bytes() const { return output; }
    size_t size() const { return output.size(); }

    void tensor_from_bytes(const void *key, size_t offset, size_t size, size_t capacity, const void *source) {
        const size_t destination = output.size();
        tensor(key, offset, size, capacity);
        if (size) std::memcpy(output.data() + destination, source, size);
    }

    // The same plan describes GPU->host capture and host->GPU restore.
    // Nonregular requests fall back to exact individual slices, never an overread.
    template<class Transfer>
    counters execute_strided(Transfer transfer) {
        counters count;
        for (const auto &group : groups) {
            const auto &first = group.requests.front();
            size_t tensor_stride = first.size, host_stride = first.size;
            bool regular = true;
            if (group.requests.size() > 1) {
                const auto &second = group.requests[1];
                regular = second.offset >= first.offset && second.destination >= first.destination;
                if (regular) {
                    tensor_stride = second.offset - first.offset;
                    host_stride = second.destination - first.destination;
                    regular = tensor_stride >= first.size && host_stride >= first.size;
                }
            }
            for (size_t i = 0; regular && i < group.requests.size(); ++i) {
                const auto &request = group.requests[i];
                // Division avoids overflow in the stride-series validation.
                regular = request.size == first.size && request.offset >= first.offset && request.destination >= first.destination;
                if (regular && i) {
                    regular = tensor_stride > 0 && host_stride > 0
                              && (request.offset - first.offset) / i == tensor_stride
                              && (request.offset - first.offset) % i == 0
                              && (request.destination - first.destination) / i == host_stride
                              && (request.destination - first.destination) % i == 0;
                }
            }
            if (regular) {
                transfer(group.key, first.offset, first.size, group.requests.size(), tensor_stride,
                         host_stride, output.data() + first.destination);
                ++count.fetch_calls;
            } else {
                for (const auto &request : group.requests) {
                    transfer(group.key, request.offset, request.size, 1, request.size, request.size,
                             output.data() + request.destination);
                    ++count.fetch_calls;
                }
            }
            for (const auto &request : group.requests) {
                ++count.tensor_requests;
                count.fetched_bytes += request.size;
                count.logical_tensor_bytes += request.size;
            }
        }
        return count;
    }

private:
    struct request { size_t offset, size, destination; };
    struct group {
        const void *key;
        size_t begin, end;
        std::vector<request> requests;
    };
    std::vector<uint8_t> output;
    std::vector<group> groups;
    std::unordered_map<const void *, size_t> index;

    size_t append(size_t size) {
        if (size > limit - output.size()) throw std::runtime_error("serialized state exceeds byte budget");
        const size_t start = output.size();
        output.resize(start + size);
        return start;
    }
};

} // namespace rbkv
