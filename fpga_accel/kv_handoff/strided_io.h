#pragma once

#include "bulk_plan.h"
#include "llama.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "ggml-backend.h"

namespace rbkv_strided {

class reader : public llama_io_read_i {
public:
    explicit reader(const std::vector<uint8_t> &input) : input(input) {
        if (input.size() > rbkv::bulk_plan::limit) throw std::runtime_error("restore state outside byte limit");
    }
    rbkv::bulk_plan plan;
    void read(void *out, size_t size) override {
        check(size);
        if (size) std::memcpy(out, input.data() + position, size);
        plan.write(input.data() + position, size);
        position += size;
    }
    void read_tensor(ggml_tensor *tensor, size_t offset, size_t size) override {
        check(size);
        plan.tensor_from_bytes(tensor, offset, size, ggml_nbytes(tensor), input.data() + position);
        position += size;
    }
    size_t n_bytes() override { return position; }

private:
    const std::vector<uint8_t> &input;
    size_t position = 0;
    void check(size_t size) const {
        if (size > input.size() - position) throw std::runtime_error("truncated native restore state");
    }
};

inline rbkv::bulk_plan::counters restore(llama_context *ctx, const std::vector<uint8_t> &state) {
    reader captured(state);
    uint32_t magic = 0;
    llama_seq_id source_sequence = -1;
    captured.read(&magic, sizeof(magic));
    captured.read(&source_sequence, sizeof(source_sequence));
    if (magic != 0xAF143CD8 || source_sequence != 0) throw std::runtime_error("unsupported raw state wrapper");
    llama_get_memory(ctx)->state_read(captured, 0, 0);
    if (captured.n_bytes() != state.size() || captured.plan.bytes() != state) {
        throw std::runtime_error("native restore parse/capture mismatch");
    }
    return captured.plan.execute_strided([](const void *key, size_t offset, size_t size, size_t rows,
                                             size_t tensor_stride, size_t host_stride, void *data) {
        ggml_backend_tensor_set_2d(const_cast<ggml_tensor *>(static_cast<const ggml_tensor *>(key)),
                                   data, offset, size, rows, tensor_stride, host_stride);
    });
}

} // namespace rbkv_strided
