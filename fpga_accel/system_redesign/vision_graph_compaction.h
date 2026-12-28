#pragma once
#include "ggml.h"
#include <cstdint>
#include <vector>

namespace vision_split {
struct report {
    int builds=0,mode=0,original_groups=0,kept_groups=0,output_groups=0,cut_applied=0;
};
// mode0: clone-all, mode1: late compact, mode2: compact after a fixed vision layer.
void configure(int mode,int cut,int original_groups,const std::vector<int32_t>&keep);
report latest();
struct graph_state {
    ggml_context *ctx;int original_groups,mode,cut;std::vector<int32_t>keep;bool applied=false;
    graph_state(ggml_context *ctx,int n_patches);
    void after_layer(int layer,ggml_tensor *&cur,int &n_pos,ggml_tensor *&positions,ggml_tensor *&deepstack);
    ggml_tensor *finish(ggml_tensor *embeddings);
};
}
