#include "ggml-cpu.h"
#include "gguf.h"
#include "../ggml/src/ggml-cpu/millrace/expert.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

struct run {
    ggml_cgraph * graph;
    ggml_cplan plan;
    std::vector<uint8_t> scratch;

    run(ggml_context * ctx, ggml_tensor * output, int threads, ggml_threadpool * pool) {
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, output);
        plan = ggml_graph_plan(graph, threads, pool);
        scratch.resize(plan.work_size);
        plan.work_data = scratch.data();
    }

    void compute() {
        GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    }
};

static void test(ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down, int threads, bool timing) {
    auto opts = ggml_threadpool_params_default(threads);
    auto * pool = ggml_threadpool_new(&opts);
    GGML_ASSERT(pool);
    std::mt19937 rng(237);
    std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
        auto * ctx = ggml_init({16u << 20, nullptr, false});
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, n);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, n);
        for (int i = 0; i < 2048*n; ++i) {
            static_cast<float *>(x->data)[i] = sample(rng);
        }
        if (n >= 8) {
            GGML_ASSERT(!millrace_expert_shapes(gate, up, down, x, ids));
            ggml_free(ctx);
            continue;
        }
        auto * g = ggml_mul_mat_id(ctx, gate, x, ids);
        auto * u = ggml_mul_mat_id(ctx, up, x, ids);
        auto * ref = ggml_mul_mat_id(ctx, down, ggml_swiglu_split(ctx, g, u), ids);
        auto * fused = millrace_experts(ctx, gate, up, down, x, ids);
        run baseline(ctx, ref, threads, pool);
        run candidate(ctx, fused, threads, pool);
        auto * route = static_cast<int32_t *>(ids->data);
        auto check = [&](int pattern) {
            const auto * a = static_cast<const float *>(ref->data);
            const auto * b = static_cast<const float *>(fused->data);
            if (std::memcmp(a, b, ggml_nbytes(ref))) {
                for (int i = 0; i < ggml_nelements(ref); ++i) {
                    if (std::memcmp(a + i, b + i, sizeof(float))) {
                        GGML_ABORT("down=%s threads=%d n=%d pattern=%d index=%d expert=%d ref=%a fused=%a",
                                   ggml_type_name(down->type), threads, n, pattern, i, route[i/2048], a[i], b[i]);
                    }
                }
            }
        };
        for (int pattern = 0; pattern < 6; ++pattern) {
            std::memset(fused->data, 0xff, ggml_nbytes(fused));
            for (int i = 0; i < n*8; ++i) {
                switch (pattern) {
                    case 0: route[i] = -1; break;
                    case 1: route[i] = i % 8; break;
                    case 2: route[i] = i == n*8 - 1 ? 255 : -1; break;
                    case 3: route[i] = i % 5 == 0 || i/8 == 1 ? -1 : i % 13; break;
                    case 4: route[i] = i; break;
                    case 5: route[i] = i % 3 == 0 ? -1 : (i + i/8*13) % 17; break;
                }
            }
            baseline.compute();
            candidate.compute();
            check(pattern);
        }
        if (timing && n <= 3) {
            for (int round = 0; round < 9; ++round) {
                auto measure = [&](run & arm) {
                    const auto start = std::chrono::steady_clock::now();
                    constexpr int reps = 32;
                    for (int k = 0; k < reps; ++k) {
                        for (int i = 0; i < n*8; ++i) {
                            route[i] = i%4 == 0 ? -1 : (round*31 + k*19 + i%8 + i/8*4)%256;
                        }
                        arm.compute();
                    }
                    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count()/reps;
                };
                double us[2];
                us[round%2] = measure(round%2 == 0 ? baseline : candidate);
                us[1 - round%2] = measure(round%2 == 0 ? candidate : baseline);
                check(6);
                if (round) {
                    printf("%s,%d,%d,%.3f,%.3f\n", ggml_type_name(down->type), n, round, us[0], us[1]);
                }
            }
        }
        ggml_free(ctx);
    }
    ggml_threadpool_free(pool);
}

static void weights(ggml_type type, const char * path) {
    auto * ctx = ggml_init({560u << 20, nullptr, false});
    GGML_ASSERT(ctx);
    ggml_tensor * w[] = {
        ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 2048, 512, 256),
        ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 2048, 512, 256),
        ggml_new_tensor_3d(ctx, type, 512, 2048, 256),
    };
    if (path) {
        ggml_context * meta = nullptr;
        auto * gguf = gguf_init_from_file(path, {true, &meta});
        GGML_ASSERT(gguf && meta);
        std::ifstream file(path, std::ios::binary);
        int layer = 0;
        for (; layer < 40; ++layer) {
            const std::string name = "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
            auto * tensor = ggml_get_tensor(meta, name.c_str());
            if (tensor && tensor->type == type) {
                break;
            }
        }
        GGML_ASSERT(layer < 40);
        const char * names[] = { "gate", "up", "down" };
        for (int j = 0; j < 3; ++j) {
            const std::string name = "blk." + std::to_string(layer) + ".ffn_" + names[j] + "_exps.weight";
            const auto id = gguf_find_tensor(gguf, name.c_str());
            auto * src = ggml_get_tensor(meta, name.c_str());
            GGML_ASSERT(id >= 0 && src && src->type == w[j]->type && ggml_are_same_shape(src, w[j]));
            file.seekg(gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, id));
            file.read(static_cast<char *>(w[j]->data), ggml_nbytes(w[j]));
            GGML_ASSERT(file);
        }
        ggml_free(meta);
        gguf_free(gguf);
    } else {
        std::mt19937 rng(198);
        std::vector<float> values(2048*512);
        std::uniform_real_distribution<float> sample(-0.125f, 0.125f);
        for (auto * tensor : w) {
            for (auto & f : values) {
                f = sample(rng);
            }
            ggml_quantize_chunk(tensor->type, values.data(), tensor->data, 0, tensor->ne[1], tensor->ne[0], nullptr);
            for (int i = 1; i < 256; ++i) {
                std::memcpy(static_cast<char *>(tensor->data) + i*tensor->nb[2], tensor->data, tensor->nb[2]);
            }
        }
    }
    for (int threads : {1, 3, 4, 8}) {
        test(w[0], w[1], w[2], threads, path && threads == 4);
    }
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 1 || argc == 2);
    ggml_cpu_init();
    if (argc == 2) {
        puts("down,tokens,round,baseline_us,v2_us");
    }
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        weights(type, argc == 2 ? argv[1] : nullptr);
    }
    fprintf(stderr, "336 fused expert outputs matched. Eight- and nine-token fallback checked.\n");
}
