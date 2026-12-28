// Same Layer 15 replay boundary as the original NX experiment, with a physical
// FPGA roundtrip in the candidate. Requires its pinned CUDA/ggml build and data.
#include "native_ffn_gate_common.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include "hybrid_shard_run.hpp"
#include "linux_shard_link.hpp"

#include <array>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>

void quantize_mmq_q8_1_cuda(const float *, const int32_t *, void *, ggml_type,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           cudaStream_t);

namespace {
using namespace native_ffn;
constexpr int width = 2560, hidden = 9728, prefix = 9472, vision = 32;
constexpr int warmups = 5, measured_pairs = 19;
using Bytes = shard_wire::Bytes;

struct Arena {
    ggml_context *ctx = ggml_init({4 << 20, nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;
    Arena() { require(ctx, "graph metadata allocation"); }
    Arena(const Arena &) = delete;
    Arena &operator=(const Arena &) = delete;
    ~Arena() { if (buffer) ggml_backend_buffer_free(buffer); ggml_free(ctx); }
    void allocate(ggml_backend_t backend) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        require(buffer, "CUDA tensor allocation failed");
    }
};

struct Graph {
    ggml_cgraph *dag;
    Graph(ggml_context *ctx, ggml_tensor *output, ggml_backend_t backend)
        : dag(ggml_new_graph_custom(ctx, 128, false)) {
        ggml_set_output(output);
        ggml_build_forward_expand(dag, output);
        for (int i = 0; i < ggml_graph_n_nodes(dag); ++i) {
            require(ggml_backend_supports_op(backend, ggml_graph_node(dag, i)), "unsupported CUDA operation");
        }
    }
    void run(ggml_backend_t backend, int forced_rows = 0) const {
        const int before = forced;
        route_rows = forced_rows;
        route_enabled = forced_rows != 0;
        const auto status = ggml_backend_graph_compute(backend, dag);
        route_enabled = false;
        native_ffn::sync();
        require(status == GGML_STATUS_SUCCESS && forced - before == (forced_rows ? 3 : 0), "unexpected MMQ dispatch");
    }
};

using Projection = std::array<ggml_tensor *, 3>;
struct Model {
    Arena arena;
    Projection full{}, clipped{};
    ggml_tensor *norm = nullptr, *slope = nullptr, *bias = nullptr;
    float epsilon = 0;
    json cold = json::array();

    Model(ggml_backend_t backend, const std::string &file, const std::string &prepared,
          const std::string &fixture, const json &manifest) {
        const auto receipt = load(prepared + "/RESULT.json");
        require(receipt.at("status") == "Q8_LAYER15_PREFIX_READY", "missing verified raw Q8 prefix");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(file.c_str(), {true, nullptr}), gguf_free);
        require(bool(meta), "GGUF metadata");
        const int key = gguf_find_key(meta.get(), "qwen3vl.attention.layer_norm_rms_epsilon");
        require(key >= 0, "original RMS epsilon property");
        epsilon = gguf_get_val_f32(meta.get(), key);
        require(epsilon == manifest.at("rms_norm_eps").get<float>(), "original RMS epsilon differs");
        const std::array<std::string, 3> parts = {{"gate", "up", "down"}};
        struct Load { ggml_tensor *tensor; uint64_t offset; std::string label; };
        std::vector<Load> original;
        for (size_t p = 0; p < parts.size(); ++p) {
            const auto name = "blk.15.ffn_" + parts[p] + ".weight";
            const int id = gguf_find_tensor(meta.get(), name.c_str());
            require(id >= 0 && gguf_get_tensor_type(meta.get(), id) == GGML_TYPE_Q8_0, "original Q8 weight required");
            const auto *shape = gguf_get_tensor_ne(meta.get(), id);
            const bool down = p == 2;
            require(shape[0] == (down ? hidden : width) && shape[1] == (down ? width : hidden) &&
                    shape[2] == 1 && shape[3] == 1, "original Q8 geometry");
            full[p] = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_Q8_0, shape[0], shape[1]);
            clipped[p] = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_Q8_0, down ? prefix : width, down ? width : prefix);
            original.push_back({full[p], gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), id), parts[p]});
        }
        const int id = gguf_find_tensor(meta.get(), "blk.15.ffn_norm.weight");
        require(id >= 0 && gguf_get_tensor_type(meta.get(), id) == GGML_TYPE_F32, "original RMS weights");
        const auto *shape = gguf_get_tensor_ne(meta.get(), id);
        require(shape[0] == width && shape[1] == 1 && shape[2] == 1 && shape[3] == 1, "original RMS geometry");
        norm = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, width);
        original.push_back({norm, gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), id), "norm"});
        slope = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, width);
        bias = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, width);
        arena.allocate(backend);
        ggml_backend_buffer_set_usage(arena.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        const auto upload = [&](ggml_tensor *tensor, const std::vector<uint8_t> &bytes, const std::string &label,
                                Clock::time_point begin, Clock::time_point loaded) {
            require(bytes.size() == ggml_nbytes(tensor), "Q8 upload length differs");
            ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
            native_ffn::sync();
            cold.push_back({{"tensor", label}, {"bytes", bytes.size()}, {"read_ms", elapsed(begin, loaded)},
                            {"upload_ms", elapsed(loaded, Clock::now())}});
        };
        std::ifstream gguf(file, std::ios::binary);
        require(bool(gguf), "open original model read-only");
        for (const auto &part : original) {
            const auto begin = Clock::now();
            std::vector<uint8_t> bytes(ggml_nbytes(part.tensor));
            gguf.seekg(part.offset);
            require(bool(gguf.read(reinterpret_cast<char *>(bytes.data()), bytes.size())), "read original Q8 weights");
            upload(part.tensor, bytes, part.label, begin, Clock::now());
        }
        for (size_t p = 0; p < parts.size(); ++p) {
            const auto begin = Clock::now();
            const auto raw_q8 = read<uint8_t>(prepared + "/" + parts[p] + "_prefix9472.q8");
            upload(clipped[p], raw_q8, parts[p] + "_prefix", begin, Clock::now());
        }
        const auto a = read<float>(fixture + "/slope.f32"), b = read<float>(fixture + "/bias.f32");
        require(a.size() == width && b.size() == width, "frozen affine geometry");
        ggml_backend_tensor_set(slope, a.data(), 0, a.size() * sizeof(float));
        ggml_backend_tensor_set(bias, b.data(), 0, b.size() * sizeof(float));
        native_ffn::sync();
    }
};

struct Replay {
    Arena arena;
    const ggml_backend_t backend;
    const std::vector<int32_t> ids;
    const std::vector<int64_t> long_ids;
    ggml_tensor *input, *ids32, *ids64, *quant_source, *prefix_output, *full_output, *hybrid_output;
    std::unique_ptr<Graph> baseline, preparation, prefix_graph, scatter;
    void *d4_device = nullptr;
    Bytes d4;

    Replay(ggml_backend_t device, const Model &weights, int rows, int refill, const std::vector<float> &activations)
        : backend(device), ids(selected(rows, refill)), long_ids(ids.begin(), ids.end()), d4(ids.size() * shard_wire::row_bytes) {
        auto *ctx = arena.ctx;
        const int64_t count = ids.size();
        input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
        ids32 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
        ids64 = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, count);
        auto *zero = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows - vision);
        prefix_for_merge = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, count);
        fpga_for_merge = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, count);
        for (auto *tensor : {input, ids32, ids64, zero, prefix_for_merge, fpga_for_merge}) ggml_set_input(tensor);

        const auto normalized_rows = [&]() {
            auto *normalized = ggml_mul(ctx, ggml_rms_norm(ctx, input, weights.epsilon), weights.norm);
            return ggml_get_rows(ctx, normalized, ids32);
        };
        const auto project = [&](const Projection &m, ggml_tensor *rows) {
            auto *gate = ggml_mul_mat(ctx, m[0], rows);
            auto *up = ggml_mul_mat(ctx, m[1], rows);
            return ggml_mul_mat(ctx, m[2], ggml_swiglu_split(ctx, gate, up));
        };
        const auto add_visual_branch = [&](ggml_tensor *values) {
            auto *visual = ggml_view_2d(ctx, input, width, vision, input->nb[1], 0);
            auto *approx = ggml_add(ctx, ggml_mul(ctx, visual, weights.slope), weights.bias);
            return ggml_set_rows(ctx, ggml_concat(ctx, approx, zero, 1), values, ids64);
        };
        full_output = add_visual_branch(project(weights.full, normalized_rows()));
        baseline.reset(new Graph(ctx, full_output, backend));
        quant_source = normalized_rows();
        preparation.reset(new Graph(ctx, quant_source, backend));
        // An independent graph input keeps the prefix from repeating RMSNorm.
        // The device copy needed to fill it is inside the hybrid timing window.
        prefix_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, count);
        ggml_set_input(prefix_input);
        prefix_output = project(weights.clipped, prefix_input);
        prefix_graph.reset(new Graph(ctx, prefix_output, backend));
        hybrid_output = add_visual_branch(ggml_add(ctx, prefix_for_merge, fpga_for_merge));
        scatter.reset(new Graph(ctx, hybrid_output, backend));
        arena.allocate(backend);
        require(ggml_is_contiguous(quant_source) && ggml_nbytes(quant_source) == ggml_nbytes(prefix_input), "D4 source layout");
        require(activations.size() == size_t(rows) * width, "original input geometry");
        ggml_backend_tensor_set(input, activations.data(), 0, activations.size() * sizeof(float));
        const std::vector<float> blank((rows - vision) * width, 0);
        ggml_backend_tensor_set(zero, blank.data(), 0, blank.size() * sizeof(float));
        require(cudaMalloc(&d4_device, d4.size()) == cudaSuccess, "D4 device allocation");
    }

    ~Replay() { if (d4_device) cudaFree(d4_device); }

    void upload_ids() const {
        ggml_backend_tensor_set(ids32, ids.data(), 0, ids.size() * sizeof(ids[0]));
        ggml_backend_tensor_set(ids64, long_ids.data(), 0, long_ids.size() * sizeof(long_ids[0]));
    }

    void prepare_hybrid() {
        preparation->run(backend);
        const auto bytes = ggml_nbytes(quant_source);
        require(cudaMemcpyAsync(prefix_input->data, quant_source->data, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess,
                "selected activation handoff");
        const int64_t rows = ids.size();
        quantize_mmq_q8_1_cuda(static_cast<const float *>(quant_source->data), nullptr, d4_device, GGML_TYPE_Q8_0,
                             width, width, width * rows, width * rows, width, rows, 1, 1, nullptr);
        require(cudaGetLastError() == cudaSuccess &&
                cudaMemcpy(d4.data(), d4_device, d4.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "native CUDA D4 quantization");
    }

    void verify_batch_d4() const {
        constexpr size_t block_bytes = 144;
        const size_t rows = ids.size();
        const auto *activations = static_cast<const float *>(quant_source->data);
        const std::array<size_t, 3> sampled_rows = {0, rows / 2, rows - 1};
        void *device_row = nullptr;
        require(cudaMalloc(&device_row, shard_wire::row_bytes) == cudaSuccess, "D4 reference allocation");
        const std::unique_ptr<void, decltype(&cudaFree)> owned(device_row, cudaFree);
        Bytes single(shard_wire::row_bytes);
        for (const auto row : sampled_rows) {
            quantize_mmq_q8_1_cuda(activations + row * width, nullptr, device_row, GGML_TYPE_Q8_0,
                                 width, width, width, width, width, 1, 1, 1, nullptr);
            require(cudaGetLastError() == cudaSuccess &&
                    cudaMemcpy(single.data(), device_row, single.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                    "single-row CUDA D4 reference");
            for (size_t offset = 0; offset < single.size(); offset += block_bytes) {
                const auto *batch_block = d4.data() + offset * rows + row * block_bytes;
                require(std::memcmp(batch_block, single.data() + offset, block_bytes) == 0,
                        "native batch CUDA D4 layout differs from single-row capture");
            }
        }
    }

    std::vector<float> fetch(const ggml_tensor *output) const {
        std::vector<float> result(ggml_nbytes(output) / sizeof(float));
        ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(float));
        return result;
    }

    void stage_merge(const Bytes &fpga) const {
        require(fpga.size() == ggml_nbytes(fpga_for_merge), "FPGA tensor byte extent");
        ggml_backend_tensor_copy(prefix_output, prefix_for_merge);
        ggml_backend_tensor_set(fpga_for_merge, fpga.data(), 0, fpga.size());
        native_ffn::sync();
    }
private:
    ggml_tensor *prefix_input = nullptr, *prefix_for_merge = nullptr, *fpga_for_merge = nullptr;
};

double milliseconds(std::chrono::nanoseconds duration) { return std::chrono::duration<double, std::milli>(duration).count(); }
} // namespace

int main(int argc, char **argv) {
    if (argc != 8) {
        std::cerr << "usage: paired_layer15 ORIGINAL_GGUF PREFIX_DIR FIXTURE_DIR RESULT_DIR BOARD_IPV4 PORT CHUNK_ROWS\n";
        return 2;
    }
    const std::string result = argv[4];
    try {
        size_t used = 0;
        const auto port = std::stoul(argv[6], &used);
        require(port > 0 && port <= 65535 && used == std::strlen(argv[6]), "board port");
        const auto chunk = std::stoul(argv[7], &used);
        require(chunk <= shard_wire::max_batch_rows && used == std::strlen(argv[7]), "link chunk size");
        cudaDeviceProp gpu{};
        require(cudaGetDeviceProperties(&gpu, 0) == cudaSuccess && gpu.major == 7 && gpu.minor == 2, "Xavier NX required");
        auto backend = ggml_backend_cuda_init(0);
        require(backend, "CUDA backend");
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend_owner(backend, ggml_backend_free);
        const std::string fixture = argv[3];
        const auto manifest = load(fixture + "/manifest.json");
        require(manifest.at("cases").size() == 5, "five original Layer 15 cases required");
        auto peer = shard_link::connect_to(shard_link::ipv4(argv[5], uint16_t(port)), std::chrono::seconds(3));
        const Model model(backend, argv[1], argv[2], fixture, manifest);
        save(result + "/WEIGHT_LOAD.json", model.cold);
        std::ofstream times(result + "/PAIRS.csv");
        times << "case_id,rows,selected,repeat,order,phase,nx_ms,hybrid_ms,prep_ms,pack_ms,fpga_link_ms,nx_prefix_ms,merge_stage_ms,merge_and_scatter_ms,relative_l2\n";
        times << std::setprecision(17);
        uint32_t next_tag = 0xfffffff0u;
        for (const auto &item : manifest.at("cases")) {
            const std::string id = item.at("case_id");
            const int rows = item.at("rows"), refill = item.at("refill_visual_rows");
            require(rows >= 68 && rows <= 72 && refill == (rows == 68 ? 4 : 80 - rows), "original exact-row choice");
            const auto inputs = read<float>(fixture + "/" + id + "_ffn_inp-15.f32");
            const auto native = read<float>(fixture + "/" + id + "_ffn_out-15.f32");
            require(native.size() == size_t(rows) * width, "original output geometry");
            Replay replay(backend, model, rows, refill, inputs);
            const int exact_rows = replay.ids.size();
            replay.upload_ids();
            replay.prepare_hybrid();
            replay.verify_batch_d4();
            raw(result + "/" + id + "_native_cuda_d4.bin", replay.d4);
            for (int repeat = 0; repeat < 1 + warmups + measured_pairs; ++repeat) {
                double nx_ms = 0, hybrid_ms = 0, prep_ms = 0, merge_stage_ms = 0, scatter_ms = 0;
                hybrid_shard::TimedReply phases;
                const auto nx = [&]() {
                    native_ffn::sync();
                    const auto start = Clock::now();
                    replay.upload_ids();
                    replay.baseline->run(backend, exact_rows);
                    nx_ms = elapsed(start, Clock::now());
                };
                const auto hybrid = [&]() {
                    native_ffn::sync();
                    const auto start = Clock::now();
                    replay.upload_ids();
                    replay.prepare_hybrid();
                    const auto prepared = Clock::now();
                    phases = hybrid_shard::dispatch(replay.d4, next_tag, [&](const Bytes &batch) {
                        const auto timeout = std::chrono::seconds(2);
                        return chunk ? shard_link::pipelined_roundtrip(peer.fd(), batch, chunk, timeout) :
                                       shard_link::roundtrip(peer.fd(), batch, timeout);
                    }, [&]() { replay.prefix_graph->run(backend, exact_rows); });
                    const auto exchanged = Clock::now();
                    replay.stage_merge(shard_wire::exact_fp32_payload(phases.reply, exact_rows, next_tag));
                    next_tag += uint32_t(exact_rows);
                    const auto staged = Clock::now();
                    replay.scatter->run(backend);
                    const auto finish = Clock::now();
                    hybrid_ms = elapsed(start, finish);
                    prep_ms = elapsed(start, prepared);
                    merge_stage_ms = elapsed(exchanged, staged);
                    scatter_ms = elapsed(staged, finish);
                };
                if (repeat % 2) { hybrid(); nx(); } else { nx(); hybrid(); }
                const auto nx_out = replay.fetch(replay.full_output), actual = replay.fetch(replay.hybrid_output);
                std::vector<float> baseline_exact, native_exact;
                for (const auto row : replay.ids) {
                    baseline_exact.insert(baseline_exact.end(), nx_out.begin() + row * width, nx_out.begin() + (row + 1) * width);
                    native_exact.insert(native_exact.end(), native.begin() + row * width, native.begin() + (row + 1) * width);
                }
                require(relative(baseline_exact, native_exact) <= 2e-5, "NX baseline differs from native exact rows");
                const auto error = relative(actual, nx_out);
                const char *phase = repeat == 0 ? "gate" : repeat <= warmups ? "warmup" : "formal";
                times << id << ',' << rows << ',' << exact_rows << ',' << repeat << ',' << (repeat % 2 ? "HYB_NX" : "NX_HYB")
                      << ',' << phase << ',' << nx_ms << ',' << hybrid_ms << ',' << prep_ms << ',' << milliseconds(phases.pack) << ','
                      << milliseconds(phases.link_and_board) << ',' << milliseconds(phases.nx_branch) << ','
                      << merge_stage_ms << ',' << scatter_ms << ',' << error << '\n';
                times.flush();
                require(bool(times) && error <= 2e-5, "paired Layer 15 precision check failed");
            }
        }
        save(result + "/COMPLETE.json", {{"status", "PHYSICAL_LAYER15_REPLAY_COMPLETE"}, {"pairs_per_case", measured_pairs},
             {"chunk_rows", chunk}, {"full_model_calls", 0}, {"gpu", gpu.name}});
        return 0;
    } catch (const std::exception &error) {
        route_enabled = false;
        save(result + "/FAILURE.json", {{"error", error.what()}});
        std::cerr << error.what() << '\n';
        return 1;
    }
}
