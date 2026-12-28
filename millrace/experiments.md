# Qwen4 inference experiments

## Verification workload

The December 27 traces used one launch each with 768 MiB of expert cache, a fixed CPU share of 0.985, a 65,536-token slot, DFlash2 with at most two draft tokens and 192 greedy output tokens. The table excludes the two-token warmup and four-token prompt tail. Large prompt batches do not enter these traces.

| Task | CPU placeholders / route positions | Fraction | Layer lookups with no expert upload | Current dispatches per projection | One per lookup |
| --- | ---: | ---: | ---: | ---: | ---: |
| LRU code | 53,545 / 74,240 | 72.12% | 2,471 | 9,280 | 3,120 |
| Warehouse code | 53,461 / 74,560 | 71.70% | 2,588 | 9,320 | 3,240 |
| Prose | 52,896 / 83,520 | 63.33% | 3,175 | 10,440 | 3,800 |

The host computes some routed experts. The corresponding device positions read zero-filled slots. The baseline Vulkan matrix-vector path dispatches once per token per projection. The last column counts dispatches if all tokens of a verification pass can share a dispatch. The counts include repeated experts. They measure work opportunities, not wall time, memory traffic or GPU utilization.

To reproduce, capture the local server's MCT1 file with `LLAMA_MOE_CACHE_TRACE` set in the server process. Keep the log at verbosity 4 through orderly shutdown. Run `python3 millrace/replay_routes.py run.trace run.log`. The replay checks full-run hits, misses, CPU assignments and upload volume against the log. Set `--skip-passes` for a different number of leading traced passes. Use one request per server and disable the adaptive cache. Keep prompts, traces and model data private.

## Skip GPU work on host routes

Set `MILLRACE_SKIP_ZERO=1` on the [launcher](serve-qwen4.sh) to send a skip marker for CPU positions in Vulkan Q4_K and Q6_K expert groups of up to eight tokens. The host cache keeps its original slot assignments and replacement policy. The shader writes the zero output before reading the weight blocks. This still launches the workgroups. The GPU can finish sooner without reducing the wait for CPU results.

The backend tests exercise negative IDs, a strided view of the IDs, 513 output rows, eight experts per token, broadcast and per-expert activations, and batch lengths 1, 2, 3 and 8. Run `test-backend-ops test -b Vulkan0 -o MUL_MAT_ID -p 'm=513,'`.

All 16 focused cases passed on the RX 6500 XT with the combined experimental build and batching disabled. The CPU reference was used for each comparison.

## Batch Vulkan expert projections

Set `MILLRACE_BATCH_EXPERTS=1` to map two to eight verification tokens onto the dispatch Y dimension. Each token has eight routes. The shader recovers the token and route independently, including when the ID tensor is a strided view. Only unfused Q4_K and Q6_K matrix-vector dispatches with eight routes use this path. Scale and bias fusions retain the original dispatch loop.

All 16 focused cases above passed with batching enabled on the same Radeon. Launch counts in the table are estimates for eligible projections. Other parts of the graph still dispatch separately.
