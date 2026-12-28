#pragma once
#include <cstdint>
#ifdef RB_MOCK_GGML
enum ggml_type { GGML_TYPE_F32=0,GGML_TYPE_F16=1,GGML_TYPE_Q8_0=8 };
#else
#include "ggml.h"
#endif

namespace mmq_route {
inline bool candidate(bool enabled,ggml_type type,int cc,int64_t rows,int64_t experts) {
    return enabled && type==GGML_TYPE_Q8_0 && cc==720 && (rows==70 || rows==126) && experts==0;
}
}
