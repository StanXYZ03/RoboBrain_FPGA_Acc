#include "bulk_plan.h"

#include <cstdio>
#include <limits>

static void require(bool value) {
    if (!value) throw std::runtime_error("CPU bulk plan check failed");
}

template<class F> static void rejects(F action) {
    bool failed = false;
    try { action(); } catch (const std::runtime_error &) { failed = true; }
    require(failed);
}

int main() {
    try {
        std::vector<uint8_t> a(32), b(16);
        for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<uint8_t>(i + 5);
        for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<uint8_t>(i + 90);
        rbkv::bulk_plan plan;
        const uint8_t marker[] = {0xD8, 0x3C, 0x14, 0xAF};
        plan.write(marker, 4);
        plan.tensor(a.data(), 8, 4, a.size());
        plan.tensor(b.data(), 0, 2, b.size());
        plan.tensor(a.data(), 3, 3, a.size());
        plan.tensor(a.data(), 9, 2, a.size());
        size_t calls = 0;
        const auto counts = plan.execute([&](const void *key, size_t offset, size_t size, void *out) {
            ++calls;
            std::memcpy(out, static_cast<const uint8_t *>(key) + offset, size);
        });
        std::vector<uint8_t> expected(marker, marker + 4);
        expected.insert(expected.end(), a.begin() + 8, a.begin() + 12);
        expected.insert(expected.end(), b.begin(), b.begin() + 2);
        expected.insert(expected.end(), a.begin() + 3, a.begin() + 6);
        expected.insert(expected.end(), a.begin() + 9, a.begin() + 11);
        require(plan.bytes() == expected);
        require(calls == 2 && counts.fetch_calls == 2);
        require(counts.tensor_requests == 4 && counts.logical_tensor_bytes == 11);
        require(counts.fetched_bytes == 11);
        rbkv::bulk_plan empty;
        require(empty.execute([](const void *, size_t, size_t, void *) { throw std::runtime_error("unexpected read"); }).fetch_calls == 0);
        rejects([&] { empty.tensor(a.data(), 33, 1, 32); });
        rejects([&] { empty.tensor(a.data(), 31, 2, 32); });
        rejects([&] { empty.tensor(nullptr, 0, 1, 32); });
        rejects([&] { empty.write(marker, rbkv::bulk_plan::limit + 1); });
        rejects([&] { empty.tensor(a.data(), std::numeric_limits<size_t>::max(), 2, 32); });
        rbkv::bulk_plan huge_span;
        huge_span.tensor(a.data(), 0, 1, rbkv::bulk_plan::limit + 1);
        huge_span.tensor(a.data(), rbkv::bulk_plan::limit, 1, rbkv::bulk_plan::limit + 1);
        rejects([&] { huge_span.execute([](const void *, size_t, size_t, void *) { throw std::logic_error("must reject before read"); }); });
        std::puts("CPU_BULK_PLAN_CHECKS 11 PASS");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
