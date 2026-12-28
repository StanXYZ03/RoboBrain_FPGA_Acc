#pragma once

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace rbkv_resume {

struct step {
    llama_token input;
    llama_token next;
    llama_pos position;
    double decode_ms;
    std::vector<float> logits;
};

inline llama_token greedy(const std::vector<float> &logits) {
    if (logits.empty()) throw std::runtime_error("empty logits");
    llama_token best = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite continuation logit");
        if (logits[i] > logits[best]) best = static_cast<llama_token>(i);
    }
    return best;
}

inline std::vector<step> chain(llama_context *ctx, const llama_vocab *vocab,
                               llama_token first, llama_pos next_position) {
    std::vector<step> result;
    llama_token current = first;
    for (int i = 0; i < 4 && !llama_vocab_is_eog(vocab, current); ++i) {
        // Native text-token batching broadcasts this scalar to all four M-RoPE lanes.
        llama_pos position = next_position + i;
        int32_t sequence_count = 1;
        llama_seq_id sequence = 0;
        llama_seq_id *sequences = &sequence;
        int8_t output = 1;
        llama_batch batch = {};
        batch.n_tokens = 1;
        batch.token = &current;
        batch.pos = &position;
        batch.n_seq_id = &sequence_count;
        batch.seq_id = &sequences;
        batch.logits = &output;
        llama_synchronize(ctx);
        const auto start = std::chrono::steady_clock::now();
        if (llama_decode(ctx, batch)) throw std::runtime_error("continuation Decode failed");
        llama_synchronize(ctx);
        const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const float *values = llama_get_logits_ith(ctx, -1);
        std::vector<float> logits(values, values + llama_vocab_n_tokens(vocab));
        const llama_token token = greedy(logits);
        result.push_back({current, token, position, elapsed, std::move(logits)});
        current = token;
    }
    return result;
}

inline void write_logits(const std::string &path, const std::vector<float> &values) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    if (!file.good()) throw std::runtime_error("continuation logits save failed");
}

inline void check(llama_context *ctx, const llama_model *model, const std::vector<uint8_t> &state,
                  llama_pos next_position, llama_token first, size_t prefix_tokens, const std::string &directory, int repeat) {
    const auto *vocab = llama_model_get_vocab(model);
    if (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1 != next_position) {
        throw std::runtime_error("mtmd next position differs from cached maximum plus one");
    }
    const auto live = chain(ctx, vocab, first, next_position);
    llama_synchronize(ctx);
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_synchronize(ctx);
    const auto start = std::chrono::steady_clock::now();
    if (llama_state_seq_set_data(ctx, state.data(), state.size(), 0) != state.size()) {
        throw std::runtime_error("short native KV restore");
    }
    llama_synchronize(ctx);
    const double restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1 != next_position) {
        throw std::runtime_error("restored M-RoPE position differs");
    }
    const auto resumed = chain(ctx, vocab, first, next_position);
    if (live.size() != resumed.size() || live.empty()) throw std::runtime_error("different continuation lengths");
    std::ofstream rows(directory + "/resume_" + std::to_string(repeat) + ".csv");
    rows << std::setprecision(12);
    rows << "step,input_token,next_token,temporal_position,live_decode_ms,resumed_decode_ms,max_logit_absdiff,logits_byte_equal\n";
    for (size_t i = 0; i < live.size(); ++i) {
        if (live[i].input != resumed[i].input || live[i].next != resumed[i].next || live[i].position != resumed[i].position) {
            throw std::runtime_error("greedy continuation differs");
        }
        double max_difference = 0;
        for (size_t j = 0; j < live[i].logits.size(); ++j) {
            max_difference = std::max(max_difference, std::abs(static_cast<double>(live[i].logits[j]) - resumed[i].logits[j]));
        }
        const bool byte_equal = std::memcmp(live[i].logits.data(), resumed[i].logits.data(), live[i].logits.size() * sizeof(float)) == 0;
        const std::string suffix = std::to_string(repeat) + "_" + std::to_string(i) + ".f32";
        write_logits(directory + "/live_logits_" + suffix, live[i].logits);
        write_logits(directory + "/resumed_logits_" + suffix, resumed[i].logits);
        rows << i << ',' << live[i].input << ',' << live[i].next << ',' << live[i].position << ','
             << live[i].decode_ms << ',' << resumed[i].decode_ms << ',' << max_difference << ',' << byte_equal << '\n';
        rows.flush();
        if (!byte_equal) throw std::runtime_error("same-cache continuation logits not byte exact");
    }
    std::ofstream meta(directory + "/restore_" + std::to_string(repeat) + ".json");
    meta << std::setprecision(12) << "{\"restore_ms\":" << restore_ms << ",\"steps_per_arm\":" << live.size()
         << ",\"first_token\":" << first << ",\"next_temporal_position\":" << next_position
         << ",\"next_text_mrope_lanes\":[" << next_position << ',' << next_position << ',' << next_position << ',' << next_position
         << "],\"prompt_tokens\":" << prefix_tokens << ",\"mtmd_delta\":" << (next_position - static_cast<llama_pos>(prefix_tokens))
         << ",\"scope\":\"Same frozen NX context clear/restore; not cross-runtime or FPGA\"}\n";
}

} // namespace rbkv_resume
