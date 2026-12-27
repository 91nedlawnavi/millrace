# Millrace

Millrace is a local llama.cpp fork for Qwen4-35B-A3B Q4_K_M on the i3-10105F and 4 GB RX 6500 XT. It starts at `197fb0673dd5a1d5fd853b8ffc90d6dd5ef9932c`, the revision used for the homelab's Vulkan expert-cache and DFlash2 benchmarks. The first milestone adds scheduler profiling to guide CPU and GPU overlap experiments.

## Build

Run these commands from the repository root on Debian with CMake, Ninja, a C++ compiler, Vulkan headers and `glslc` available.

```sh
cmake -S . -B build-millrace -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_MTMD=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CONNECT=OFF
cmake --build build-millrace --target llama-server llama-bench -j 4
```

## Matched coding replay

Run one server at a time. The launcher uses the existing GGUF pair under `~/models/qwen4-35b-a3b-uncensored/`, a 65,536-token slot, four pinned physical cores for batch and generation, an 896 MiB expert cache, two DFlash2 draft tokens, and a user service capped at 21 GiB with zero swap allowance. `MILLRACE_MODELS` overrides the model directory. Run the resident profile with enough available RAM for the roughly 19 GiB process. For a disk-backed smoke test set `MILLRACE_LOAD_MODE=mmap` for each comparison run.

```sh
mkdir -p .millrace
MILLRACE_PROFILE=1 millrace/serve-qwen4.sh build-millrace/bin/llama-server \
  > .millrace/profile.log 2>&1
```

Once the loopback server is ready, run the probe in another terminal and stop the server to flush the profile.

```sh
python3 millrace/probe-qwen4.py > .millrace/profile.json
systemctl --user stop millrace-qwen4.service
rg 'millrace_profile:' .millrace/profile.log
```

The probe sends the exact token IDs from the earlier LRU coding test and records the generated token IDs, draft counts and timings. The default asks for 256 output tokens. Compare with the stock binary passed to the same launcher. For throughput comparisons use profiling disabled, keep the same load mode and clock policy, and repeat both run orders. Use `--output-tokens` to shorten a smoke test.

## Timing fields

`MILLRACE_PROFILE=1` emits process-lifetime scheduler totals at orderly shutdown. Logs group each scheduler instance by backend and include warmup. All durations are host wall time in microseconds.

| Field | Scope |
| --- | --- |
| `input_us` | Non-weight inputs, including existing copy waits and the host-input safety sync |
| `prefetch_us` | Work performed by the split's input prefetch call |
| `weight_us` | Host-weight input handling, including existing copy waits and the callback |
| `weight_callback_us` | Host-weight callback time already included in `weight_us` |
| `compute_call_us` | Time inside the backend graph call. CPU compute is synchronous. Vulkan can return with work queued. |
| `transition_wait_us` | Explicit wait on the previous backend for a cross-backend split with no inputs |
| `sync_us` | Explicit backend sync time at scheduler-wide synchronization points |

Copy and sync durations can include GPU work already queued. Compare the host buckets with request timings and expert-cache counters before attributing time to CPU math, device kernels or PCIe transfers.

## Acceptance for an optimization

Use the pinned stock build and the optimized build with identical weights, prompts, cache settings and output limits. Check exact greedy tokens and draft acceptance on the short coding fixture. Then replay a cold session near 65,000 input tokens with a recall check, a validated tool call and tool result, and a cached follow-up. Record cold prefill, cached time to first token, generation speed, total task time, storage reads, peak RAM and VRAM, swap and GPU evictions. Use repeated runs with exclusive access to inference resources before drawing a performance conclusion.
