#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace late_compaction {
inline std::vector<int> rows(int n, int image_tokens, int text_tokens,
                             const std::vector<int> &groups) {
    if (image_tokens < 1 || text_tokens < 5 || n != image_tokens + text_tokens ||
        n > 192 || groups.empty() || groups.size() > size_t(image_tokens))
        throw std::runtime_error("compaction geometry");
    int previous = -1;
    for (int id : groups) {
        if (id <= previous || id < 0 || id >= image_tokens)
            throw std::runtime_error("unsorted, duplicate or out-of-range group");
        previous = id;
    }
    std::vector<int> result = {0, 1, 2, 3};
    for (int id : groups) result.push_back(4 + id);
    for (int i = 4 + image_tokens; i < n; ++i) result.push_back(i);
    return result;
}

// Copy whole projected rows and all MRoPE axes. Never renumber positions.
template<class Prefix>
Prefix apply(const Prefix &source, const std::vector<int> &groups, int width = 10240) {
    const auto keep = rows(source.n, source.image_tokens, source.text_tokens, groups);
    if (width < 1 || source.values.size() != size_t(source.n) * width ||
        source.pos.size() != size_t(source.n) * 4 ||
        source.text_ids.size() != size_t(source.text_tokens))
        throw std::runtime_error("compaction buffer size");
    Prefix result;
    result.n = int(keep.size());
    result.image_tokens = int(groups.size());
    result.text_tokens = source.text_tokens;
    result.next = source.next;
    result.text_ids = source.text_ids;
    result.values.resize(size_t(result.n) * width);
    result.pos.resize(size_t(result.n) * 4);
    for (int i = 0; i < result.n; ++i) {
        std::copy_n(source.values.data() + size_t(keep[i]) * width, width,
                    result.values.data() + size_t(i) * width);
        for (int axis = 0; axis < 4; ++axis)
            result.pos[axis * result.n + i] = source.pos[axis * source.n + keep[i]];
    }
    return result;
}
} // namespace late_compaction
