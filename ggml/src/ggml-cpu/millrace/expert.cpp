#include "expert.h"

#include "../ggml-cpu-impl.h"
#include "../quants.h"
#include "../vec.h"

#include <cstdint>
#include <cstring>

#if !defined(__x86_64__) || !defined(__AVX2__) || !defined(__FMA__)
#error "Millrace V2 requires x86-64 with AVX2 and FMA"
#endif

struct millrace_job {
    uint8_t expert;
    uint8_t first;
    uint8_t second;
};

static_assert(sizeof(millrace_job) == 3, "Rust job layout");
extern "C" int32_t millrace_group_routes(const int32_t * ids, size_t count, millrace_job * jobs);

namespace {

template<int width>
void project(const ggml_tensor * w, int expert, int start, int end, const block_q8_K * a, const block_q8_K * b,
             float * out_a, float * out_b) {
    const auto * weights = static_cast<const char *>(w->data) + expert*w->nb[2] + start*w->nb[1];
    if (b && w->type == GGML_TYPE_Q4_K) {
        for (int i = 0; i < end - start; ++i) {
            ggml_vec_dot_q4_K_q8_K_pair(width, out_a + i, out_b + i, weights + i*w->nb[1], a, b);
        }
    } else {
        const auto dot = w->type == GGML_TYPE_Q4_K ? ggml_vec_dot_q4_K_q8_K : ggml_vec_dot_q6_K_q8_K;
        for (int i = 0; i < end - start; ++i) {
            dot(width, out_a + i, 0, weights + i*w->nb[1], 0, a, 0, 1);
            if (b) {
                dot(width, out_b + i, 0, weights + i*w->nb[1], 0, b, 0, 1);
            }
        }
    }
}

} // namespace

void millrace_compute_experts(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * gate = dst->src[0];
    const ggml_tensor * up   = dst->src[1];
    const ggml_tensor * down = dst->src[2];
    const ggml_tensor * x    = dst->src[3];
    const ggml_tensor * ids  = dst->src[4];
    GGML_ASSERT(millrace_expert_shapes(gate, up, down, x, ids));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && dst->ne[0] == 2048 &&
                dst->ne[1] == 8 && dst->ne[2] == x->ne[2] && dst->ne[3] == 1);

    const int ith = params->ith;
    const int nth = params->nth;
    const int count = (int) ggml_nelements(ids);
    const auto * routes = static_cast<const int32_t *>(ids->data);
    millrace_job jobs[64];
    const int n = millrace_group_routes(routes, count, jobs);
    GGML_ASSERT(n >= 0 && n <= count);
    auto * y = static_cast<float *>(dst->data);
    for (int i = ith; i < count; i += nth) {
        if (routes[i] == -1) {
            std::memset(y + i*2048, 0, 2048*sizeof(float));
        }
    }
    if (n == 0) {
        return;
    }

    // Quantize only the inputs used by this worker. Each intermediate tile is one Q8_K block.
    alignas(64) block_q8_K inputs[8][8];
    bool ready[8] = {};
    const auto input = [&](int slot) -> const block_q8_K * {
        const int token = slot / 8;
        if (!ready[token]) {
            quantize_row_q8_K(static_cast<const float *>(x->data) + token*2048, inputs[token], 2048);
            ready[token] = true;
        }
        return inputs[token];
    };
    GGML_ASSERT(params->wsize >= size_t(count)*2*sizeof(block_q8_K));
    auto * hidden = static_cast<block_q8_K *>(params->wdata);
    for (int tile = ith; tile < 2*n; tile += nth) {
        const auto j = jobs[tile / 2];
        const int half = tile % 2;
        const int start = half*256;
        const auto * a = input(j.first);
        const auto * b = j.second == UINT8_MAX ? nullptr : input(j.second);
        alignas(64) float g[2][256], u[2][256], act[256];
        project<2048>(gate, j.expert, start, start + 256, a, b, g[0], g[1]);
        project<2048>(up,   j.expert, start, start + 256, a, b, u[0], u[1]);
        for (int k = 0; k < (b ? 2 : 1); ++k) {
            ggml_vec_swiglu_f32(256, act, g[k], u[k]);
            quantize_row_q8_K(act, hidden + 2*(k ? j.second : j.first) + half, 256);
        }
    }

    // Every worker needs both halves for its down projection rows.
    ggml_barrier(params->threadpool);
    const int start = 2048*ith/nth;
    const int end = 2048*(ith + 1)/nth;
    for (int i = 0; i < n; ++i) {
        const auto j = jobs[i];
        const bool pair = j.second != UINT8_MAX;
        project<512>(down, j.expert, start, end, hidden + 2*j.first, pair ? hidden + 2*j.second : nullptr,
                     y + j.first*2048 + start, pair ? y + j.second*2048 + start : nullptr);
    }
}
