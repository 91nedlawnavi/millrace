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

## Paired AVX2 dot products

`MILLRACE_PAIR_Q4=1` enables an x86-64 AVX2/FMA path for Q4_K host experts with 512 or 2,048 input elements, eight routes, F32 activations and up to three tokens. If a chunk has two activations for the same expert, the kernel unpacks each weight block once and maintains two accumulators. It retains the normal Q8_K activation quantization and summation order. Single activations, triples in one chunk and Q6_K use the original dot products.

On the i3-10105F, 72 synthetic tensor outputs matched the baseline byte for byte (16,809,984 bytes). Fixtures included masked routes, shared routes, four and eight threads, the three projection shapes below, and batches up to nine tokens. A separate [paired timing test](benchmarks/qwen4-2026-12-28-cpu.csv) loaded both libraries into one process, alternating which library went first. The four physical cores used `GOMP_SPINCOUNT=10000`. Each timed pair consisted of 128 calls per arm with 256 experts. For token t and route r, every fourth route was masked and other expert IDs advanced by four per token and 19 per call, modulo 256. The final tensors matched after every pair.

| Weight, input width, output rows | 1 token | 2 tokens | 3 tokens |
| --- | ---: | ---: | ---: |
| Q4_K, 2048, 512 | +0.58% | -4.92% | -7.36% |
| Q4_K, 512, 2048 | +0.37% | -2.21% | -11.04% |
| Q6_K, 512, 2048 | -0.12% | +0.56% | +0.63% |

Entries are the median of eight paired changes in operation time. Negative means faster. The single-token and Q6_K rows measure variation in the fallback path. Actual gains depend on how often exactly two activations share a host expert and how much of that work overlaps the GPU.

## Reuse selected expert IDs

With `MILLRACE_DIRECT_ROUTES=1` the cache callback also fills a small host tensor from the selected IDs it has just read for placement. The CPU projection reads this view in place of a second transfer of the IDs and a host row lookup. It uses 256 bytes per eligible layer with eight routes and up to eight tokens. The device still has to finish selecting experts before the cache can plan each layer.

The first 128-token LRU run matched the baseline token IDs and accepted the same 73 of 105 drafts. Time savings depend on the scheduler and where it already waits for other tensors.

## Adaptive draft length

`MILLRACE_ADAPTIVE_DRAFT=1` starts each request at depth two, drops to one after a DFlash2 round with no accepted tokens, and returns to two after a successful prediction. Each sequence has its own state. This applies only to non-probabilistic DFlash2 with maximum depth two and minimum depth at most one. The n-gram drafter keeps its own policy.

**Output changed in the first LRU test.** The first mismatch in greedy generation occurred at output token 17. The server accepted 70 of 99 drafts, compared with 73 of 105 at fixed depth. Changing verification batches can change the numerical path. This experiment stays off and is excluded from like-for-like speed comparisons.

## Separate prompt and verification thread counts

Set `MILLRACE_SPLIT_THREADS=1 MILLRACE_PREFILL_THREADS=3` to try three batch threads while retaining four for Qwen4 verification. The launcher pins batch workers to the first N logical CPUs (1 through 8, default 4). With split mode off, the batch setting applies to all multi-token graphs. Split mode sends Qwen4 target microbatches of up to eight tokens to the generation pool, including short prompt tails. This heuristic covers the maximum seven-token n-gram draft plus its anchor.

The 128-token LRU check with three batch threads preserved all token IDs. The launcher rejects out-of-range counts and arithmetic expressions.
