# Millrace

Millrace is a local llama.cpp fork for Qwen4-35B-A3B Q4_K_M on the i3-10105F and 4 GB RX 6500 XT. It starts at `197fb0673dd5a1d5fd853b8ffc90d6dd5ef9932c`, the revision used for the homelab's Vulkan expert-cache and DFlash2 benchmarks. The [reference benchmarks](benchmarks.md) cover cold and warm coding, CPU use, and a near-64K tool workflow.

The [six Qwen4 experiments](experiments.md) include a paired AVX2 kernel, Vulkan dispatch changes and their [per-request timings](benchmarks/qwen4-2026-12-28.csv). All six are opt-in. The combined AVX2 and Vulkan path reached 20.26 tok/s on the warm 256-token LRU replay. Gains varied across workloads.

The optional [Millrace V2 backend](v2/README.md) combines a Rust route planner with AVX2 host experts for Qwen4. Its 64K probe checks recall, a schema-constrained tool call and a cached follow-up. The backend and the independent DFlash2 full-block experiment default to off.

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

Run one server at a time. The launcher uses the existing GGUF pair under `~/models/qwen4-35b-a3b-uncensored/`, a 65,536-token slot, four pinned physical cores for batch and generation, two DFlash2 draft tokens, and a user service capped at 21 GiB with zero swap allowance. `MILLRACE_MODELS` overrides the model directory. It must contain `Qwen4-35B-A3B-Q4_K_M.gguf` and `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`. The reference target identifies as `Qwen4-35B-A3B-UNCENSORED` by dealignai and is 37,449,203,072 bytes. The reference [drafter GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/tree/66d7eb473e4a26ce6331e7cf78a2551b439e341a) is provided separately.

With at least 20 GiB of available RAM it selects resident loading with an 896 MiB expert cache. With less available RAM it selects memory mapping with a 768 MiB cache. The resident threshold allows for the roughly 19 GiB Qwen4 process. The 768 MiB setting left VRAM headroom for the active desktop in local tests. Set `MILLRACE_LOAD_MODE` and `MILLRACE_CACHE_MIB` explicitly when comparing runs. `MILLRACE_CACHE_CPU_SHARE` sets the share of remaining cache misses computed by the CPU.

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

For the paired coding workload, send the LRU probe and then the calendar probe to the same fresh server. Prompt caching is disabled for both requests. The calendar task uses the [saved token IDs](benchmarks/qwen4-2026-12-27-prompts.json). The short prefill timing probe uses the first 368 and last 16 tokens of the 4K fixture and requests 12 output tokens by default. Run it on a separate server.

```sh
python3 millrace/probe-qwen4.py --output-tokens 192 > .millrace/lru.json
python3 millrace/probe-qwen4.py --task calendar --output-tokens 192 > .millrace/calendar.json
```

```sh
python3 millrace/probe-qwen4.py --task prefill-384 > .millrace/prefill.json
```

## Expert I/O experiments

`MILLRACE_PREFETCH_EXPERTS=1` asks the kernel to read the selected host experts as soon as their routes are known. `MILLRACE_STAGE_EXPERTS=1` gives each device with an expert cache up to 16 MiB of pinned host memory to queue uploads without a synchronous pageable copy for each expert. Both settings are opt-in.

```sh
MILLRACE_PREFETCH_EXPERTS=1 MILLRACE_STAGE_EXPERTS=1 \
  millrace/serve-qwen4.sh build-millrace/bin/llama-server
```

`MILLRACE_SLOT_DIR` enables slot snapshots in the given directory for a near-full context replay. The control and the optimized server can restore the same slot before receiving an identical continuation.

For builds that use GNU OpenMP, set `GOMP_SPINCOUNT` on the launcher to adjust how long worker threads spin before sleeping. In two warm coding replays, `GOMP_SPINCOUNT=10000` cut CPU time from 49.72 to 30.77 seconds per request and changed generation from 14.55 to 14.04 tokens/s. Compare latency on your workload before adopting a value.

## Adaptive expert cache experiment

`MILLRACE_ADAPTIVE_CACHE=1` uses a 0.95 CPU share of cache misses for the first 16 cache lookups of each layer, then 0.995. The count includes startup warmup and lasts for the lifetime of the cache. The existing fill policy applies while slots are empty. With the experiment enabled, `MILLRACE_CACHE_CPU_SHARE` overrides the final CPU share and caps the initial share.

```sh
MILLRACE_ADAPTIVE_CACHE=1 millrace/serve-qwen4.sh build-millrace/bin/llama-server
```

The reference desktop tests returned different greedy tokens and accepted fewer drafts with this schedule. Compare generated token IDs, draft acceptance and wall time across matched requests. Start a fresh server for each run to measure the initial schedule.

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

See the [Qwen4 experiments](experiments.md) for the measured routing workload and replay procedure.
