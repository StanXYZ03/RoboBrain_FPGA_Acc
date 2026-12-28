#pragma once
#include "mmq_route_policy.h"

namespace mmq_request_route {
// Opt-in for one reviewed Prefill request, never a global Decode override.
inline bool candidate(bool enabled, ggml_type type, int cc, int64_t rows,
                      int64_t experts, int64_t expected_rows) {
    return enabled && type == GGML_TYPE_Q8_0 && cc == 720 && experts == 0 &&
           expected_rows >= 2 && expected_rows <= 128 && rows == expected_rows;
}
}
