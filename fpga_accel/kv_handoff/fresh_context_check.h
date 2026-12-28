#pragma once

#include "resume_check.h"
#include "strided_io.h"
#include <memory>

namespace rbkv_fresh {

inline void check(llama_context *ctx, llama_model *model, const std::vector<uint8_t> &state,
                  llama_pos next_position, llama_token first, size_t prefix_tokens, const std::string &directory, int repeat) {
    if (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1 != next_position) throw std::runtime_error("initial position mismatch");
    const auto *vocab = llama_model_get_vocab(model);
    const auto live = rbkv_resume::chain(ctx, vocab, first, next_position);
    llama_synchronize(ctx);
    const auto init_start = std::chrono::steady_clock::now();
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
    std::unique_ptr<llama_context, decltype(&llama_free)> fresh(llama_init_from_model(model, cp), llama_free);
    if (!fresh) throw std::runtime_error("fresh language context creation failed");
    if (llama_memory_seq_pos_max(llama_get_memory(fresh.get()), 0) != -1) throw std::runtime_error("fresh context is not empty");
    llama_memory_clear(llama_get_memory(fresh.get()), true);
    llama_synchronize(fresh.get());
    const double init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - init_start).count();
    auto start = std::chrono::steady_clock::now();
    const auto counts = rbkv_strided::restore(fresh.get(), state);
    llama_synchronize(fresh.get());
    const double restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (llama_memory_seq_pos_max(llama_get_memory(fresh.get()), 0) + 1 != next_position) throw std::runtime_error("fresh restored position differs");
    const auto resumed = rbkv_resume::chain(fresh.get(), vocab, first, next_position);
    if (live.empty() || live.size() != resumed.size()) throw std::runtime_error("fresh continuation length differs");
    std::ofstream rows(directory + "/resume_" + std::to_string(repeat) + ".csv");
    rows << std::setprecision(12);
    rows << "step,input_token,next_token,temporal_position,live_decode_ms,resumed_decode_ms,max_logit_absdiff,logits_byte_equal\n";
    for (size_t i = 0; i < live.size(); ++i) {
        if (live[i].input != resumed[i].input || live[i].next != resumed[i].next || live[i].position != resumed[i].position) {
            throw std::runtime_error("fresh-context greedy continuation differs");
        }
        const bool equal = std::memcmp(live[i].logits.data(), resumed[i].logits.data(), live[i].logits.size() * sizeof(float)) == 0;
        double difference = 0;
        for (size_t j = 0; j < live[i].logits.size(); ++j) {
            difference = std::max(difference, std::abs(static_cast<double>(live[i].logits[j]) - resumed[i].logits[j]));
        }
        const std::string suffix = std::to_string(repeat) + "_" + std::to_string(i) + ".f32";
        rbkv_resume::write_logits(directory + "/live_logits_" + suffix, live[i].logits);
        rbkv_resume::write_logits(directory + "/resumed_logits_" + suffix, resumed[i].logits);
        rows << i << ',' << live[i].input << ',' << live[i].next << ',' << live[i].position << ','
             << live[i].decode_ms << ',' << resumed[i].decode_ms << ',' << difference << ',' << equal << '\n';
        rows.flush();
        if (!equal) throw std::runtime_error("fresh-context full logits not byte exact");
    }
    std::ofstream meta(directory + "/restore_" + std::to_string(repeat) + ".json");
    meta << std::setprecision(12) << "{\"restore_ms\":" << restore_ms << ",\"fresh_context_init_ms\":" << init_ms
         << ",\"fresh_context_used\":true,\"empty_before_restore\":true,\"shared_model_weights_only\":true"
         << ",\"tensor_requests\":" << counts.tensor_requests << ",\"transfer_calls\":" << counts.fetch_calls
         << ",\"transferred_bytes\":" << counts.fetched_bytes << ",\"steps_per_arm\":" << live.size()
         << ",\"first_token\":" << first << ",\"next_temporal_position\":" << next_position << ",\"next_text_mrope_lanes\":["
         << next_position << ',' << next_position << ',' << next_position << ',' << next_position
         << "],\"prompt_tokens\":" << prefix_tokens << ",\"mtmd_delta\":" << (next_position - static_cast<llama_pos>(prefix_tokens))
         << ",\"scope\":\"Fresh NX language context sharing only model weights; no visual forward in fresh context; not cross-runtime/FPGA\"}\n";
}

} // namespace rbkv_fresh
