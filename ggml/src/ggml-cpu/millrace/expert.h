#pragma once

#include "ggml.h"

#define MILLRACE_EXPERT_OP "millrace_qwen4_experts_v2"

#ifdef __cplusplus
struct ggml_compute_params;
void millrace_compute_experts(const ggml_compute_params * params, ggml_tensor * dst);

inline bool millrace_expert_shapes(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down,
                                   const ggml_tensor * x, const ggml_tensor * ids) {
    return gate && up && down && x && ids &&
            gate->type == GGML_TYPE_Q4_K && up->type == GGML_TYPE_Q4_K &&
            (down->type == GGML_TYPE_Q4_K || down->type == GGML_TYPE_Q6_K) &&
            gate->ne[0] == 2048 && gate->ne[1] == 512 && gate->ne[2] == 256 && gate->ne[3] == 1 &&
            ggml_are_same_shape(gate, up) &&
            down->ne[0] == 512 && down->ne[1] == 2048 && down->ne[2] == 256 && down->ne[3] == 1 &&
            x->type == GGML_TYPE_F32 && x->ne[0] == 2048 && x->ne[1] == 1 && x->ne[3] == 1 &&
            ids->type == GGML_TYPE_I32 && ids->ne[0] == 8 && ids->ne[1] == x->ne[2] && ggml_is_matrix(ids) &&
            x->ne[2] >= 1 && x->ne[2] < 8 &&
            ggml_is_contiguous(gate) && ggml_is_contiguous(up) && ggml_is_contiguous(down) &&
            ggml_is_contiguous(x) && ggml_is_contiguous(ids);
}

inline ggml_tensor * millrace_experts(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up,
                                      ggml_tensor * down, ggml_tensor * x, ggml_tensor * ids) {
    GGML_ASSERT(millrace_expert_shapes(gate, up, down, x, ids));
    ggml_tensor * args[] = { gate, up, down, x, ids };
    static char id[] = MILLRACE_EXPERT_OP;
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, 8, x->ne[2], 1, args, 5, nullptr, GGML_N_TASKS_MAX, id);
}
#endif
