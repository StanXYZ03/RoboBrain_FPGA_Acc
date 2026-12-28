#include "bulk_plan.h"
#include "llama.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>

static double milliseconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

class capture_writer : public llama_io_write_i {
public:
    rbkv::bulk_plan plan;
    void write(const void *source, size_t size) override { plan.write(source, size); }
    void write_tensor(ggml_tensor *tensor, size_t offset, size_t size) override {
        plan.tensor(tensor, offset, size, ggml_nbytes(tensor));
    }
    size_t n_bytes() override { return plan.size(); }
};

static void save(const std::string &path, const std::vector<uint8_t> &bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    if (!file.good()) throw std::runtime_error("state save failed");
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
        std::ofstream rows(std::string(argv[4]) + "/paired.csv");
        rows << std::setprecision(12);
        rows << "repeat,warmup,prompt_tokens,next_temporal_position,prefix_ms,reference_ms,bulk_ms,reference_first,native_bytes,tensor_requests,bulk_fetch_calls,bulk_fetched_bytes,logical_tensor_bytes,first_greedy_token,byte_equal\n";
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
            const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
            const float *logits = llama_get_logits_ith(ctx.get(), -1);
            int first_token = 0;
            for (int i = 0; i < vocabulary; ++i) {
                if (!std::isfinite(logits[i])) throw std::runtime_error("invalid prefix logits");
                if (logits[i] > logits[first_token]) first_token = i;
            }
            std::vector<uint8_t> reference, bulk;
            rbkv::bulk_plan::counters counts;
            double reference_ms = 0, bulk_ms = 0;
            auto export_reference = [&]() {
                llama_synchronize(ctx.get());
                auto begin = std::chrono::steady_clock::now();
                const size_t size = llama_state_seq_get_size(ctx.get(), 0);
                if (!size || size > rbkv::bulk_plan::limit) throw std::runtime_error("state outside bound");
                reference.resize(size);
                if (llama_state_seq_get_data(ctx.get(), reference.data(), reference.size(), 0) != size) {
                    throw std::runtime_error("short reference export");
                }
                llama_synchronize(ctx.get());
                reference_ms = milliseconds(begin);
            };
            auto export_bulk = [&]() {
                llama_synchronize(ctx.get());
                auto begin = std::chrono::steady_clock::now();
                const size_t expected = llama_state_seq_get_size(ctx.get(), 0);
                if (!expected || expected > rbkv::bulk_plan::limit) throw std::runtime_error("state outside bound");
                capture_writer writer;
                const uint32_t magic = 0xAF143CD8;
                const llama_seq_id sequence = 0;
                writer.write(&magic, sizeof(magic));
                writer.write(&sequence, sizeof(sequence));
                llama_get_memory(ctx.get())->state_write(writer, sequence, 0);
                if (writer.n_bytes() != expected) throw std::runtime_error("captured state size differs");
                counts = writer.plan.execute([](const void *key, size_t offset, size_t size, void *out) {
                    ggml_backend_tensor_get(const_cast<ggml_tensor *>(static_cast<const ggml_tensor *>(key)), out, offset, size);
                });
                bulk = writer.plan.bytes();
                llama_synchronize(ctx.get());
                bulk_ms = milliseconds(begin);
            };
            const bool reference_first = repeat % 2 == 0;
            if (reference_first) { export_reference(); export_bulk(); }
            else { export_bulk(); export_reference(); }
            if (reference != bulk) throw std::runtime_error("bulk/reference native bytes differ");
            save(std::string(argv[4]) + "/reference_" + std::to_string(repeat) + ".bin", reference);
            save(std::string(argv[4]) + "/bulk_" + std::to_string(repeat) + ".bin", bulk);
            rows << repeat << ',' << (repeat == 0) << ',' << tokens << ',' << next << ',' << prefix_ms << ','
                 << reference_ms << ',' << bulk_ms << ',' << reference_first << ',' << bulk.size() << ','
                 << counts.tensor_requests << ',' << counts.fetch_calls << ',' << counts.fetched_bytes << ','
                 << counts.logical_tensor_bytes << ',' << first_token << ",1\n";
            rows.flush();
            std::printf("BULK_EXPORT repeat=%d ref_ms=%.3f bulk_ms=%.3f requests=%zu reads=%zu equal=1\n",
                        repeat, reference_ms, bulk_ms, counts.tensor_requests, counts.fetch_calls);
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "BULK_EXPORT_FAIL: %s\n", error.what());
        return 1;
    }
}
