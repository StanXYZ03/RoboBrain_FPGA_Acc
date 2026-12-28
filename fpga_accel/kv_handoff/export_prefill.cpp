#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static double milliseconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    try {
        ggml_backend_load_all();
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        if (!model) throw std::runtime_error("model load failed");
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
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx) throw std::runtime_error("context creation failed");
        auto vp = mtmd_context_params_default();
        vp.use_gpu = true;
        vp.n_threads = 4;
        vp.image_min_tokens = 64;
        vp.image_max_tokens = 96;
        vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        vp.warmup = false;
        std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision(
            mtmd_init_from_file(argv[2], model.get(), vp), mtmd_free);
        if (!vision) throw std::runtime_error("vision load failed");
        auto image = mtmd_helper_bitmap_init_from_file(vision.get(), argv[3], false);
        std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(image.bitmap, mtmd_bitmap_free);
        if (!bitmap) throw std::runtime_error("JPG decode failed");
        const std::string content = std::string(mtmd_default_marker()) + "\nDescribe the main subject of this image in one short sentence.";
        llama_chat_message message = {"user", content.c_str()};
        std::vector<char> prompt(4096);
        int length = llama_chat_apply_template(llama_model_chat_template(model.get(), nullptr),
                                               &message, 1, true, prompt.data(), prompt.size());
        if (length <= 0 || length >= static_cast<int>(prompt.size())) throw std::runtime_error("unsupported/oversized chat template");
        std::ofstream(std::string(argv[4]) + "/prompt.txt").write(prompt.data(), length);
        std::ofstream rows(std::string(argv[4]) + "/export.csv");
        rows << "repeat,warmup,prompt_tokens,next_temporal_position,prefix_wall_ms,export_ms,state_bytes\n";
        for (int repeat = 0; repeat < 4; ++repeat) {
            llama_synchronize(ctx.get());
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
                mtmd_input_chunks_init(), mtmd_input_chunks_free);
            mtmd_input_text text = {prompt.data(), static_cast<size_t>(length), true, true};
            const mtmd_bitmap *images[] = {bitmap.get()};
            if (mtmd_tokenize(vision.get(), chunks.get(), &text, images, 1)) throw std::runtime_error("tokenization failed");
            const size_t tokens = mtmd_helper_get_n_tokens(chunks.get());
            llama_pos next = 0;
            llama_synchronize(ctx.get());
            auto start = std::chrono::steady_clock::now();
            if (mtmd_helper_eval_chunks(vision.get(), ctx.get(), chunks.get(), 0, 0, 128, true, &next)) {
                throw std::runtime_error("multimodal prefill failed");
            }
            llama_synchronize(ctx.get());
            const double prefix_ms = milliseconds(start);
            start = std::chrono::steady_clock::now();
            const size_t size = llama_state_seq_get_size(ctx.get(), 0);
            if (!size || size > (128u << 20)) throw std::runtime_error("state size outside bound");
            std::vector<uint8_t> state(size);
            if (llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) != size) {
                throw std::runtime_error("short state export");
            }
            llama_synchronize(ctx.get());
            const double export_ms = milliseconds(start);
            const std::string path = std::string(argv[4]) + "/prefix_" + std::to_string(repeat) + ".bin";
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(state.data()), state.size());
            if (!out.good()) throw std::runtime_error("state write failed");
            rows << repeat << ',' << (repeat == 0) << ',' << tokens << ',' << next << ','
                 << prefix_ms << ',' << export_ms << ',' << size << '\n';
            rows.flush();
            std::printf("PREFILL_EXPORT repeat=%d tokens=%zu next=%d bytes=%zu\n", repeat, tokens, next, size);
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "PREFILL_EXPORT_FAIL: %s\n", e.what());
        return 1;
    }
}
