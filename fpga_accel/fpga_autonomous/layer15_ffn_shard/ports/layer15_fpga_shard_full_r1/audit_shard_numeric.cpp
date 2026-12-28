// Independent CPU audit of the shard arithmetic on every captured input row.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr size_t hidden = 256, width = 2560, group_size = 32;
constexpr uint32_t one = 1u << 24;
struct Group { float scale; std::array<int8_t, group_size> code; };
using Table = std::array<uint32_t, 4097>;

float half(uint16_t bits) {
    const unsigned exponent = (bits >> 10) & 31;
    if (exponent == 31) throw std::runtime_error("weight scale must be finite");
    const unsigned fraction = bits & 1023;
    float value = exponent ? std::ldexp(float(1024 + fraction), int(exponent) - 25)
                           : std::ldexp(float(fraction), -24);
    return bits & 0x8000 ? -value : value;
}

std::vector<Group> weights(const std::string &path, size_t count) {
    std::ifstream source(path, std::ios::binary);
    std::vector<Group> output(count);
    for (auto &group : output) {
        uint8_t bytes[34];
        if (!source.read(reinterpret_cast<char *>(bytes), sizeof(bytes))) throw std::runtime_error("short Q8 weight file");
        group.scale = half(uint16_t(bytes[0] | uint16_t(bytes[1]) << 8));
        for (size_t i = 0; i < group_size; ++i) group.code[i] = int8_t(bytes[i + 2]);
    }
    if (source.peek() != EOF) throw std::runtime_error("excess Q8 weight data");
    return output;
}

std::vector<Group> quantize(const float *values, size_t count) {
    std::vector<Group> output(count / group_size);
    for (auto &group : output) {
        float largest = 0;
        for (size_t i = 0; i < group_size; ++i) {
            if (!std::isfinite(values[i])) throw std::runtime_error("non-finite activation");
            largest = std::max(largest, std::abs(values[i]));
        }
        const float inverse = largest ? 127.0f / largest : 0.0f;
        group.scale = largest ? 1.0f / inverse : 0.0f;
        for (size_t i = 0; i < group_size; ++i) group.code[i] = int8_t(std::round(values[i] * inverse));
        values += group_size;
    }
    return output;
}

std::vector<float> project(const std::vector<Group> &x, const std::vector<Group> &w) {
    if (x.empty() || w.size() % x.size()) throw std::runtime_error("projection geometry");
    std::vector<float> output(w.size() / x.size());
    for (size_t out = 0; out < output.size(); ++out) {
        float accumulator = 0.0f;
        for (size_t block = 0; block < x.size(); ++block) {
            const auto &group = x[block];
            const auto &weight = w[out * x.size() + block];
            int32_t dot = 0;
            for (size_t i = 0; i < group_size; ++i) dot += int32_t(group.code[i]) * weight.code[i];
            const float scale = group.scale * weight.scale;
            const float term = scale * float(dot);
            accumulator += term;
        }
        output[out] = accumulator;
    }
    return output;
}

float approximate(const Table &table, float g, float u) {
    uint32_t pos = one;
    if (std::abs(g) < 16.0f) {
        const uint32_t q = uint32_t(std::abs(g) * 1048576.0f);
        const unsigned idx = q >> 12;
        pos = table[idx] + ((table[idx + 1] - table[idx]) * (q & 4095) + 2048) / 4096;
    }
    const uint32_t p = g < 0 ? one - pos : pos;
    return (g * (float(p) / float(one))) * u;
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) return 2;
    try {
        const std::string root = std::string(argv[1]) + '/';
        const auto gate = weights(root + "gate_tail256.q8", hidden * width / group_size);
        const auto up = weights(root + "up_tail256.q8", hidden * width / group_size);
        const auto down = weights(root + "down_tail256.q8", width * hidden / group_size);
        Table table{};
        std::ifstream rom(argv[2]);
        for (auto &entry : table) if (!(rom >> std::hex >> entry)) throw std::runtime_error("truncated sigmoid ROM");
        std::ifstream rows(argv[3], std::ios::binary);
        std::ofstream result(argv[4]);
        std::ofstream raw_down;
        if (argc == 6) {
            raw_down.open(argv[5], std::ios::binary);
            if (!raw_down) throw std::runtime_error("cannot start the raw FP32 audit output");
        }
        std::array<float, width> input{};
        std::array<float, hidden> fixed{}, reference{};
        result << std::setprecision(17);
        result << "row,down_rel_l2,down_max_abs,changed_q8_codes,changed_q8_scales,max_abs_gate\n";
        size_t row = 0;
        while (rows.read(reinterpret_cast<char *>(input.data()), sizeof(input))) {
            auto qx = quantize(input.data(), width);
            const auto g = project(qx, gate), u = project(qx, up);
            float abs_gate = 0;
            for (size_t i = 0; i < hidden; ++i) {
                abs_gate = std::max(abs_gate, std::abs(g[i]));
                fixed[i] = approximate(table, g[i], u[i]);
                reference[i] = float(double(g[i]) / (1.0 + std::exp(-double(g[i])))) * u[i];
            }
            const auto a = quantize(fixed.data(), hidden), b = quantize(reference.data(), hidden);
            const auto da = project(a, down), db = project(b, down);
            if (raw_down.is_open() && !raw_down.write(reinterpret_cast<const char *>(da.data()), da.size() * sizeof(float))) {
                throw std::runtime_error("cannot write the raw FP32 audit output");
            }
            size_t codes = 0, scales = 0;
            for (size_t j = 0; j < a.size(); ++j) {
                scales += a[j].scale != b[j].scale;
                for (size_t k = 0; k < group_size; ++k) codes += a[j].code[k] != b[j].code[k];
            }
            double norm = 0, error = 0, abs_error = 0;
            for (size_t j = 0; j < da.size(); ++j) {
                const double diff = double(da[j]) - db[j];
                abs_error = std::max(abs_error, std::abs(diff));
                error += diff * diff;
                norm += double(db[j]) * db[j];
            }
            result << row++ << ',' << std::sqrt(error / std::max(norm, 1e-30)) << ',' << abs_error << ','
                   << codes << ',' << scales << ',' << abs_gate << '\n';
        }
        if (!row || rows.gcount() != 0 || !result) throw std::runtime_error("activation or result extent");
        std::cout << "SHARD_CPU_NUMERIC_ROWS " << row << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
