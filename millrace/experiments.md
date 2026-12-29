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

## December 28 screening results

The [per-request measurements](benchmarks/qwen4-2026-12-28.csv) are in run order. Each server used one 65,536-token slot, the same Q4_K_M GGUF pair, Q4_0 K/V, greedy decoding and a fixed 0.985 CPU miss share. The host was headless. The i3-10105F used the `powersave` governor and the RX 6500 XT used `auto`. The baseline was the existing Millrace build at `15790535b`. The candidate was built with all six changes in the worktree before they were committed separately through `7c38a92fb`. Local server slot reporting was unchanged between arms. The baseline here measures the incremental effect over the previous Millrace version.

Use the [build and probe instructions](README.md) with these environment variables on the launcher. Add only the switches under test. Each run starts a new server. File cache contents persist between runs.

```sh
MILLRACE_LOAD_MODE=mmap MILLRACE_CACHE_MIB=768 MILLRACE_PREFETCH_EXPERTS=1 \
  MILLRACE_STAGE_EXPERTS=1 GOMP_SPINCOUNT=10000 \
  millrace/serve-qwen4.sh build-millrace/bin/llama-server
```

| 45 input tokens, 128 output tokens | Generation tok/s | Request reads MiB |
| --- | ---: | ---: |
| Previous build, base-warm1 and base-warm2 | 16.27 / 16.92 | 0.03 / 0 |
| Candidate, all six off (control) | 13.81 / 16.43 | 75.13 / 1.60 |
| Skip GPU zero slots (skip) | 14.25 / 14.54 | 2.69 / 0 |
| Vulkan batching (batch) | 16.70 / 16.98 | 0 / 3.01 |
| Direct CPU IDs (route) | 16.78 / 13.56 | 0 / 10.50 |
| AVX2 pairs (pair) | 17.01 / 16.85 | 0 / 0 |
| All four compute switches | 14.79 / 10.35 | 0 / 1017.57 |
| Adaptive draft depth (draft) | 12.81 / 11.82 | 294.42 / 436.93 |
| Separate pools, three prompt workers (split-t3) | 12.92 | 179.93 |

The initial baseline read 3,586 MiB during the request and yielded 6.13 tok/s. Comparing it with the later warm runs would inflate any gain. All fixed-depth runs returned identical tokens and accepted 73/105 drafts. Both adaptive runs returned the same alternative token sequence. The fastest individual switches were close to the spread between warm baseline runs.

### Reading the CSV

Names combine the switches above. The suffix distinguishes trials. Rates and prompt times come from the server. Wall time is measured at the client. Read counts come from the server process during each request. Ready time and reads cover startup separately. CPU seconds, peak temperature, GPU memory use, server RSS, VRAM evictions, swap and package throttle count changes cover the whole server run. For multi-request runs these values repeat. Output fingerprints are the first 12 hex digits of SHA-256 over Python's default JSON encoding of the token list, or the text for a streamed continuation. Equality checks used the complete outputs.

### Quota-limited prompt processing

For the 384-token probe, p1 and p2 used a 200% service CPU quota after startup. The three-thread runs processed 39.12 and 48.72 prompt tokens/s. The four-thread runs processed 15.74 and 22.23. The first four-thread trial had 2,648 MiB of reads. On the second trials three workers still finished prefill in 7.88 s versus 17.27 s with four. Each produced the same 12 tokens. The brief output budget stopped before the end of the recovery phrase. These rows measure throughput only.

## Two coding prompts, 192 output tokens each

Each fresh server received the same 45-token LRU and 60-token calendar requests, in that order. After one warmup server, the order was baseline, AVX2, AVX2 plus Vulkan batching, then the reverse order. The c1 and c2 trials matched all output tokens. LRU accepted 113/154 drafts and calendar accepted 115/148.

| Setting | LRU tok/s, mean | Calendar tok/s, mean | Both requests, seconds by trial | Both requests, MiB read by trial |
| --- | ---: | ---: | ---: | ---: |
| Previous build | 16.25 | 15.89 | 28.67 / 24.60 | 592 / 107 |
| AVX2 | 17.25 | 16.77 | 26.37 / 23.99 | 402 / 83 |
| AVX2 and Vulkan batching | 15.24 | 15.83 | 25.83 / 28.90 | 215 / 183 |

AVX2 alone reduced mean combined request time from 26.64 to 25.18 seconds (5.5%). Both orders favored AVX2, with a smaller advantage on the second pass. Disk reads also favored AVX2 in each comparison. Two trials per arm leave the size of the kernel's contribution uncertain.

## Restored near-full slot and tool checks

Both servers restored the same synthetic 65,181-token slot, processed a 37-token suffix, recalled the phrase at the beginning of the history, streamed identical 128-token continuations and accepted 77/104 drafts. They then independently restored the slot again and produced a schema-constrained inventory lookup with the expected phrase. The result turn reused 65,252 tokens and returned the supplied status in both cases.

| Setting | Restore s | First token s | Generation tok/s | Continuation reads MiB | Tool call s | Result turn s | Tool requests and restore reads MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous build | 2.18 | 3.64 | 10.59 | 1,305 | 5.78 | 2.51 | 946 |
| AVX2 and Vulkan batching | 0.51 | 2.40 | 12.54 | 403 | 4.13 | 2.10 | 215 |

First token and wall times exclude restoration. Read counts include restoration. The candidate ran second and read far less data, so treat this as a compatibility check. A separate short OpenAI-compatible chat request with all four compute switches enabled returned the expected inventory function and argument and correctly used the tool result on the next turn. Fresh 65K prefill remains untested on this build.

## Prompt processing without the quota

The 384-token probe ran again with no CPU quota, a three-worker warmup, then four, three, three and four batch workers. Each server used four verification workers. All five runs reproduced the 12 output tokens and 6/8 accepted drafts from the quota-limited trials.

| Batch workers | Prompt tok/s, u1 and u2 | Prompt time s | Request reads MiB |
| --- | ---: | ---: | ---: |
| 4 | 38.02 / 75.53 | 10.10 / 5.08 | 60.30 / 0 |
| 3 | 62.61 / 64.32 | 6.13 / 5.97 | 49.10 / 0.10 |

The ranking reversed between passes. With nearly zero reads, four workers completed the prompt 0.89 seconds faster. Keep four workers on the uncapped server. The earlier three-worker advantage applies to the tested quota and workload.

## 256-token LRU replay

Each fresh server handled only the 45-token LRU request. The order after warmup was previous build, AVX2, AVX2 plus Vulkan batching, then the reverse order. All seven servers returned the same 256 tokens and accepted 155/197 drafts. The first 192 output tokens also matched the shorter LRU trials.

| Setting | Generation tok/s, long1 and long2 | Request wall s | Request reads MiB |
| --- | ---: | ---: | ---: |
| Previous build | 14.74 / 19.87 | 18.86 / 14.11 | 111.36 / 0 |
| AVX2 | 19.73 / 19.92 | 14.32 / 14.06 | 2.49 / 0 |
| AVX2 and Vulkan batching | 20.25 / 20.27 | 13.85 / 13.84 | 0 / 0 |

The two combined runs averaged 20.26 tok/s. Against the one baseline run with zero request reads, that was 1.95% faster and saved 0.26 seconds per request. The first baseline had substantially more disk activity. The combined changes also lost time on the 192-token LRU test. Keep all six switches off by default.

An earlier single 25.16 tok/s LRU run used resident loading, an 896 MiB expert cache and accepted 162/185 drafts. The current memory-mapped profile used 768 MiB and accepted fewer drafts. These results do not isolate a change in engine speed between those profiles.

### Reproduce the combined run

Start a fresh test server for each pass. Use the same command without the first two switches for the previous build, with the corresponding path to its binary. Run the default 256-token probe once after each server becomes ready.

```sh
MILLRACE_PAIR_Q4=1 MILLRACE_BATCH_EXPERTS=1 \
  MILLRACE_LOAD_MODE=mmap MILLRACE_CACHE_MIB=768 MILLRACE_PREFETCH_EXPERTS=1 \
  MILLRACE_STAGE_EXPERTS=1 GOMP_SPINCOUNT=10000 \
  millrace/serve-qwen4.sh build-millrace/bin/llama-server
```

```sh
python3 millrace/probe-qwen4.py
```

Across 44 fresh server launches the peak sampled package temperature was 78 C, GPU memory use reached 3,762 MiB and server RSS reached 17,032 MiB. The model service used zero swap. The driver reported no VRAM evictions and the package throttle counter did not increase. The CSV includes 50 timed requests from 43 servers. The short tool-only run is described in the compatibility checks above.
