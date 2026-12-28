#include "vision_graph_compaction.h"
#include <algorithm>
#include <mutex>
#include <stdexcept>

namespace vision_split {
namespace {
std::mutex lock;
int current_mode=0,current_cut=6,expected_groups=88;
std::vector<int32_t>current_keep;
report last;

ggml_tensor *gather(ggml_context *ctx,ggml_tensor *x,const std::vector<int32_t>&ids,int stride) {
    if(!x || x->ne[2]!=1 || x->ne[3]!=1 || ids.empty())throw std::runtime_error("gather geometry");
    ggml_tensor *out=nullptr;
    for(int id:ids) {
        if(id<0 || (id+1)*stride>x->ne[1])throw std::runtime_error("gather index");
        auto *v=ggml_cont(ctx,ggml_view_2d(ctx,x,x->ne[0],stride,x->nb[1],id*stride*x->nb[1]));
        out=out?ggml_concat(ctx,out,v,1):v;
    }
    return out;
}
}

void configure(int mode,int cut,int groups,const std::vector<int32_t>&keep) {
    if(mode<0 || mode>2 || cut<1 || cut>24 || groups<1 || keep.empty() ||
       !std::is_sorted(keep.begin(),keep.end()) || std::adjacent_find(keep.begin(),keep.end())!=keep.end() ||
       keep.front()<0 || keep.back()>=groups)throw std::runtime_error("invalid fixed selection");
    std::lock_guard<std::mutex>guard(lock);
    current_mode=mode;current_cut=cut;expected_groups=groups;current_keep=keep;
}
report latest(){std::lock_guard<std::mutex>guard(lock);return last;}
graph_state::graph_state(ggml_context *c,int n_patches):ctx(c),original_groups(n_patches/4) {
    if(n_patches<=0 || n_patches%4)throw std::runtime_error("patch groups");
    std::lock_guard<std::mutex>guard(lock);mode=current_mode;cut=current_cut;keep=current_keep;
    // Reservation graphs can have other image dimensions; only the frozen case is compacted.
    if(original_groups!=expected_groups || keep.empty())mode=0;
    ++last.builds;last.mode=mode;last.original_groups=original_groups;last.kept_groups=mode?keep.size():original_groups;
    last.output_groups=0;last.cut_applied=0;
}

void graph_state::after_layer(int layer,ggml_tensor *&cur,int &n_pos,ggml_tensor *&positions,ggml_tensor *&deepstack) {
    if(mode!=2 || layer!=cut)return;
    if(applied || n_pos!=4*original_groups || cur->ne[1]!=n_pos || ggml_nelements(positions)!=4*n_pos)
        throw std::runtime_error("cut state mismatch");
    cur=gather(ctx,cur,keep,4);
    // The native processor still fills the original axis-major position input.
    auto *p=ggml_reshape_2d(ctx,positions,n_pos,4);
    p=ggml_cont(ctx,ggml_transpose(ctx,p));
    p=gather(ctx,p,keep,4);
    p=ggml_cont(ctx,ggml_transpose(ctx,p));
    n_pos=4*keep.size();positions=ggml_reshape_1d(ctx,p,4*n_pos);
    if(deepstack)deepstack=gather(ctx,deepstack,keep,1);
    applied=true;std::lock_guard<std::mutex>guard(lock);last.cut_applied=layer;
}

ggml_tensor *graph_state::finish(ggml_tensor *embedding) {
    if(mode==2 && !applied)throw std::runtime_error("cut missing");
    if(mode==1)embedding=gather(ctx,embedding,keep,1);
    if(mode) {
        if(embedding->ne[1]!=int64_t(keep.size()))throw std::runtime_error("compact output count");
        // Compatibility adapter: keep native clip output size, with zero rows at removed groups.
        // This is not the final compact hardware transport API.
        auto *zero=ggml_scale(ctx,ggml_cont(ctx,ggml_view_2d(ctx,embedding,embedding->ne[0],1,embedding->nb[1],0)),0.f);
        ggml_tensor *expanded=nullptr;size_t j=0;
        for(int g=0;g<original_groups;++g) {
            ggml_tensor *v=zero;
            if(j<keep.size() && keep[j]==g) {
                v=ggml_cont(ctx,ggml_view_2d(ctx,embedding,embedding->ne[0],1,embedding->nb[1],j*embedding->nb[1]));++j;
            }
            expanded=expanded?ggml_concat(ctx,expanded,v,1):v;
        }
        embedding=expanded;
    }
    std::lock_guard<std::mutex>guard(lock);last.output_groups=embedding->ne[1];return embedding;
}
}
