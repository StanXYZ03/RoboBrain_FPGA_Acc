#pragma once
#include "mmq_route_policy.h"
#include <vector>

namespace mmq_route {
struct decision {
    ggml_type type;int cc;int64_t rows,experts;
    bool forced,original_called,selected;
};
void begin(bool enable_candidate);
std::vector<decision> finish();
}
