#include "resume_check.h"
#include "strided_io.h"
#include "ggml-backend.h"

#include <cstdio>
#include <memory>

static std::vector<uint8_t> read_state(const std::string &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || file.tellg() > static_cast<std::streamoff>(rbkv::bulk_plan::limit)) {
        throw std::runtime_error("invalid state file size");
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(file.tellg()));
    file.seekg(0);
    file.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
    if (!file.good()) throw std::runtime_error("short state file read");
    return bytes;
}

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    try {
        const llama_token first = std::stoi(argv[3]);
        const llama_pos position = std::stoi(argv[4]);
        ggml_backend_load_all();
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], mp), llama_model_free);
        if (!model) throw std::runtime_error("model load failed");
        const auto *vocab = llama_model_get_vocab(model.get());
        if (first < 0 || first >= llama_vocab_n_tokens(vocab) || position < 0) throw std::runtime_error("invalid first token/position");
        auto cp = llama_context_default_params();
        cp.n_ctx = 512;
        cp.n_batch = 128;
        cp.n_ubatch = 128;
        cp.n_seq_max = 1;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx) throw std::runtime_error("context creation failed");
        std::ofstream summary(std::string(argv[5]) + "/isolated.csv");
        summary << std::setprecision(12) << "repeat,warmup,restore_ms,steps,tensor_requests,transfer_calls,transferred_bytes\n";
        for (int repeat = 0; repeat < 4; ++repeat) {
            const auto state = read_state(std::string(argv[2]) + "/bulk_" + std::to_string(repeat) + ".bin");
            llama_synchronize(ctx.get());
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            llama_synchronize(ctx.get());
            if (llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) != -1) throw std::runtime_error("isolated context not empty");
            const auto start = std::chrono::steady_clock::now();
            const auto counts = rbkv_strided::restore(ctx.get(), state);
            llama_synchronize(ctx.get());
            const double restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) + 1 != position) throw std::runtime_error("restored position differs");
            const auto steps = rbkv_resume::chain(ctx.get(), vocab, first, position);
            if (steps.empty()) throw std::runtime_error("no continuation steps");
            std::ofstream rows(std::string(argv[5]) + "/steps_" + std::to_string(repeat) + ".csv");
            rows << std::setprecision(12) << "step,input_token,next_token,temporal_position,decode_ms\n";
            for (size_t index = 0; index < steps.size(); ++index) {
                const auto &item = steps[index];
                rbkv_resume::write_logits(std::string(argv[5]) + "/isolated_logits_" + std::to_string(repeat) + "_" + std::to_string(index) + ".f32", item.logits);
                rows << index << ',' << item.input << ',' << item.next << ',' << item.position << ',' << item.decode_ms << '\n';
            }
            summary << repeat << ',' << (repeat == 0) << ',' << restore_ms << ',' << steps.size() << ','
                    << counts.tensor_requests << ',' << counts.fetch_calls << ',' << counts.fetched_bytes << '\n';
            summary.flush();
            std::printf("ISOLATED_DECODE repeat=%d steps=%zu restore_ms=%.3f\n", repeat, steps.size(), restore_ms);
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "ISOLATED_FAIL: %s\n", error.what());
        return 1;
    }
}
