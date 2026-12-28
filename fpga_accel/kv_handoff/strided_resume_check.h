#pragma once

#include "resume_check.h"
#include "strided_io.h"

namespace rbkv_2d_resume {

inline void check(llama_context *ctx, const llama_model *model, const std::vector<uint8_t> &state,
                  llama_pos next_position, llama_token first, size_t prefix_tokens, const std::string &directory, int repeat) {
    if (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1 != next_position) {
        throw std::runtime_error("initial text position mismatch");
    }
    const auto *vocab = llama_model_get_vocab(model);
    const auto live = rbkv_resume::chain(ctx, vocab, first, next_position);
    std::vector<rbkv_resume::step> native, strided;
    double native_ms = 0, strided_ms = 0;
    rbkv::bulk_plan::counters counts;
    auto run = [&](bool use_strided) {
        llama_synchronize(ctx);
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_synchronize(ctx);
        const auto start = std::chrono::steady_clock::now();
        if (use_strided) counts = rbkv_strided::restore(ctx, state);
        else if (llama_state_seq_set_data(ctx, state.data(), state.size(), 0) != state.size()) {
            throw std::runtime_error("short native restore");
        }
        llama_synchronize(ctx);
        const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1 != next_position) {
            throw std::runtime_error("restored position mismatch");
        }
        auto chain = rbkv_resume::chain(ctx, vocab, first, next_position);
        if (use_strided) { strided_ms = elapsed; strided = std::move(chain); }
        else { native_ms = elapsed; native = std::move(chain); }
    };
    const bool native_first = repeat % 2 == 0;
    if (native_first) { run(false); run(true); }
    else { run(true); run(false); }
    if (live.empty() || live.size() != native.size() || live.size() != strided.size()) {
        throw std::runtime_error("different native/2D continuation lengths");
    }
    std::ofstream rows(directory + "/resume_" + std::to_string(repeat) + ".csv");
    rows << std::setprecision(12);
    rows << "step,input_token,next_token,temporal_position,live_decode_ms,resumed_decode_ms,native_decode_ms,max_logit_absdiff,logits_byte_equal,native_logits_byte_equal\n";
    for (size_t i = 0; i < live.size(); ++i) {
        if (live[i].input != native[i].input || live[i].input != strided[i].input
                || live[i].next != native[i].next || live[i].next != strided[i].next) {
            throw std::runtime_error("three-arm greedy continuation differs");
        }
        const size_t bytes = live[i].logits.size() * sizeof(float);
        const bool native_equal = std::memcmp(live[i].logits.data(), native[i].logits.data(), bytes) == 0;
        const bool strided_equal = std::memcmp(live[i].logits.data(), strided[i].logits.data(), bytes) == 0;
        const std::string suffix = std::to_string(repeat) + "_" + std::to_string(i) + ".f32";
        rbkv_resume::write_logits(directory + "/live_logits_" + suffix, live[i].logits);
        rbkv_resume::write_logits(directory + "/native_logits_" + suffix, native[i].logits);
        rbkv_resume::write_logits(directory + "/resumed_logits_" + suffix, strided[i].logits);
        double difference = 0;
        for (size_t j = 0; j < live[i].logits.size(); ++j) {
            difference = std::max(difference, std::abs(static_cast<double>(live[i].logits[j]) - strided[i].logits[j]));
        }
        rows << i << ',' << live[i].input << ',' << live[i].next << ',' << live[i].position << ','
             << live[i].decode_ms << ',' << strided[i].decode_ms << ',' << native[i].decode_ms << ','
             << difference << ',' << strided_equal << ',' << native_equal << '\n';
        rows.flush();
        if (!native_equal || !strided_equal) throw std::runtime_error("three-arm full logits not byte exact");
    }
    std::ofstream meta(directory + "/restore_" + std::to_string(repeat) + ".json");
    meta << std::setprecision(12) << "{\"restore_ms\":" << strided_ms << ",\"native_restore_ms\":" << native_ms
         << ",\"native_first\":" << (native_first ? "true" : "false")
         << ",\"tensor_requests\":" << counts.tensor_requests << ",\"transfer_calls\":" << counts.fetch_calls
         << ",\"transferred_bytes\":" << counts.fetched_bytes
         << ",\"steps_per_arm\":" << live.size() << ",\"first_token\":" << first
         << ",\"next_temporal_position\":" << next_position << ",\"next_text_mrope_lanes\":["
         << next_position << ',' << next_position << ',' << next_position << ',' << next_position
         << "],\"prompt_tokens\":" << prefix_tokens << ",\"mtmd_delta\":" << (next_position - static_cast<llama_pos>(prefix_tokens))
         << ",\"scope\":\"Same NX context live/native/2D restore; not FPGA or cross-runtime\"}\n";
}

} // namespace rbkv_2d_resume
