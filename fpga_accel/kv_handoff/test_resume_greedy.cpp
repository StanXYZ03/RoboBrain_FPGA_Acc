#include "resume_check.h"
#include <limits>
#include <cstdio>

static void require(bool condition) {
    if (!condition) throw std::runtime_error("greedy CPU check failed");
}

int main() {
    try {
        require(rbkv_resume::greedy({1, 2, 3}) == 2);
        require(rbkv_resume::greedy({3, 3, 2}) == 0);
        require(rbkv_resume::greedy({-3, -1, -2}) == 1);
        int rejected = 0;
        for (const auto &values : std::vector<std::vector<float>>{
                 {}, {0, std::numeric_limits<float>::quiet_NaN()}, {std::numeric_limits<float>::infinity()}}) {
            try { rbkv_resume::greedy(values); } catch (const std::runtime_error &) { ++rejected; }
        }
        require(rejected == 3);
        std::puts("CPU_RESUME_GREEDY_CHECKS 6 PASS");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
