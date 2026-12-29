# Millrace

Millrace is an MIT-licensed fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) for running large mixture-of-experts models on a small Vulkan GPU and system RAM. The reference setup runs Qwen4-35B-A3B at a 65,536-token context on Debian with an Intel i3-10105F, 24 GB of RAM, and a Radeon RX 6500 XT with 4 GB of VRAM.

Millrace adds opt-in CPU and Vulkan scheduler profiling, route-based expert prefetch, and batched uploads through pinned host memory. Its Qwen4 launcher selects a load mode and expert-cache size from available RAM and runs the server on loopback.

[Build and run Millrace](millrace/README.md) · [V2 backend and 64K tests](millrace/v2/README.md) · [Benchmark results and method](millrace/benchmarks.md) · [License](LICENSE)

## Results on the reference host

| Workload | Control | Millrace I/O enabled |
| --- | ---: | ---: |
| Cache-cold coding generation | 3.62 tok/s | **4.77 tok/s** |
| Warm coding generation | 14.46 tok/s | 14.28 tok/s |

These are averages of two runs per setting with identical generated tokens and draft acceptance in each comparison. The control uses the same build with expert prefetch and pinned staging disabled. On a separate fresh 64,997-token prompt, Qwen4 recalled an early value in a tool call and reused 65,029 tokens on the tool-result turn. That run recorded zero model swap and zero GPU evictions.

## Upstream and models

Millrace starts from [llama.cpp commit `197fb06`](https://github.com/ggml-org/llama.cpp/commit/197fb0673dd5a1d5fd853b8ffc90d6dd5ef9932c), which includes the [Qwen4 DFlash2 changes](https://github.com/ggml-org/llama.cpp/pull/33695). The upstream [build guide](docs/build.md) and [server API reference](tools/server/README.md) are included. The Qwen4 model and drafter GGUFs are supplied separately under their respective licenses.
