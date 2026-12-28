// Read-only activation ABI probe for the frozen Jetson CUDA build.
#include "ggml.h"
#include <cuda_runtime_api.h>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

// Declaration checked against the exported symbol in the frozen NX build.
void quantize_mmq_q8_1_cuda(const float *, const int32_t *, void *, ggml_type,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           cudaStream_t);

static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

struct DeviceBytes {
    explicit DeviceBytes(size_t count) { check(cudaMalloc(&ptr, count)); }
    ~DeviceBytes() { cudaFree(ptr); }
    DeviceBytes(const DeviceBytes &) = delete;
    DeviceBytes &operator=(const DeviceBytes &) = delete;
    void *ptr = nullptr;
};

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "usage: capture_cuda_d4 FP32_INPUT ROW RAW_D4_OUTPUT\n";
        return 2;
    }
    try {
        constexpr int width = 2560;
        constexpr int output_bytes = width / 128 * 144;
        const int row = std::stoi(argv[2]);
        if (row < 0 || row >= 256) throw std::runtime_error("invalid source row");
        std::ifstream input(argv[1], std::ios::binary);
        input.seekg(int64_t(row) * width * sizeof(float));
        std::vector<float> activations(width);
        if (!input.read(reinterpret_cast<char *>(activations.data()), width * sizeof(float))) {
            throw std::runtime_error("requested FP32 activation row unavailable");
        }
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        if (prop.major != 7 || prop.minor != 2) throw std::runtime_error("expected Xavier NX SM72");
        DeviceBytes x(width * sizeof(float)), y(output_bytes);
        check(cudaMemcpy(x.ptr, activations.data(), width * sizeof(float), cudaMemcpyHostToDevice));
        quantize_mmq_q8_1_cuda(static_cast<float *>(x.ptr), nullptr, y.ptr, GGML_TYPE_Q8_0,
                              width, width, width, width, width, 1, 1, 1, nullptr);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        std::vector<char> bytes(output_bytes);
        check(cudaMemcpy(bytes.data(), y.ptr, bytes.size(), cudaMemcpyDeviceToHost));
        std::ofstream out(argv[3], std::ios::binary);
        if (!out.write(bytes.data(), bytes.size())) throw std::runtime_error("raw D4 output write");
        out.close();
        if (!out) throw std::runtime_error("raw D4 output close");
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
