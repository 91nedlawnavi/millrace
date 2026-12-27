# Reference benchmarks

The Debian reference host used an Intel i3-10105F, 24 GB DDR4, a Radeon RX 6500 XT with 4 GB VRAM, and a SATA SSD. A desktop session was active. The server used one 65,536-token slot, Q4_0 K/V, an expert cache of 768 MiB, a 21 GiB memory limit, and zero swap allowance for the model service. CPU and GPU clocks used their desktop policies.

## Expert I/O

Each run loaded the same Qwen4-35B-A3B Q4_K_M target and the same [Q4_K_M DFlash2 drafter](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/tree/66d7eb473e4a26ce6331e7cf78a2551b439e341a). The [coding probe](probe-qwen4.py) sent the same 45-token input with greedy sampling and prompt caching disabled. The control used the same Millrace build with both I/O changes disabled. The I/O runs enabled route-based prefetch and pinned staging together. The cold runs started with zero resident page-cache bytes for both GGUF files, as reported by `fincore`.

| File cache | Setting | Output tokens | Generation tok/s | Request wall s | Sampled reads MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Cold | Control A | 128 | 3.59 | 67.79 | 17,480.4 |
| Cold | I/O enabled A | 128 | 4.67 | 57.24 | 15,796.4 |
| Cold | I/O enabled B | 128 | 4.86 | 56.10 | 15,736.7 |
| Cold | Control B | 128 | 3.64 | 64.78 | 17,499.6 |
| Warm | Control A | 192 | 14.44 | 14.72 | 6.9 |
| Warm | I/O enabled A | 192 | 14.16 | 14.86 | 0.0 |
| Warm | I/O enabled B | 192 | 14.40 | 14.68 | 0.0 |
| Warm | Control B | 192 | 14.47 | 14.67 | 0.0 |

Sampled reads include part of model startup. The request wall time starts at submission and includes prompt evaluation and generation. In each group the output token IDs and draft acceptance were identical. The model used zero swap and the driver reported zero GPU evictions. The cold pairs averaged 32% higher generation throughput and 15% lower request wall time. The warm pairs were within about 1% of each other in generation throughput.

To repeat the replay, use the [launcher](README.md) with `MILLRACE_LOAD_MODE=mmap` and `MILLRACE_CACHE_MIB=768` for both settings. Set `MILLRACE_PREFETCH_EXPERTS=1` and `MILLRACE_STAGE_EXPERTS=1` for the I/O runs. Use one fresh server per run and pass `--output-tokens 128` or `--output-tokens 192` to the coding probe. Record the model-file cache state and repeat both run orders.

## OpenMP CPU use

On the same 192-token warm coding replay, the default GNU OpenMP settings averaged 49.72 CPU seconds and 14.55 tok/s. Setting `GOMP_SPINCOUNT=10000` averaged 30.77 CPU seconds and 14.04 tok/s, a 38% reduction in aggregate CPU time with about 4% lower generation throughput. Each setting was tested twice and returned identical tokens and draft acceptance.

## Fresh near-64K tool workflow

A separate synthetic inventory session evaluated 64,997 prompt tokens and recovered an early code as an OpenAI-compatible tool argument. Prefill took 21m 23s. The tool-result turn reused 65,029 tokens and returned the fixture value in 1.60 seconds. Peak sampled RSS was 17,618 MiB and peak GPU VRAM use was 3,940 MiB. The model used zero swap and reported zero GPU evictions. A temporary CPU quota was applied during the run after thermal throttling, so this is a functional qualification on the reference host.

## Qwen4 cache and prefill experiments

The 27 December 2026 tests used the experimental build based on `d51e38edb` and the same desktop reference settings. Each run started a fresh server. The [measurements](benchmarks/qwen4-2026-12-27.csv) cover 22 completed launches. CSV storage reads are process read deltas during each request. Uploads, cache hit rate, readiness time and resource peaks describe the entire launch and are repeated on each of its rows. All completed runs recorded zero model swap, reported VRAM evictions and additional CPU package throttles.

### Adaptive CPU share

The experiment assigns 95% of misses to the CPU for the first 16 cache lookups of each layer after applying the existing empty-slot fill rule, then uses 99.5%. It includes the synthetic warmup and prompt-tail lookups. The [launcher](README.md#adaptive-expert-cache-experiment) keeps a constant CPU share of 98.5% by default.

In the traced run, GPU expert uploads fell from 3,522.09 to 2,513.37 MiB across startup and two requests, a reduction of 28.6%. The offline simulator reproduced server counters on both traces. Earlier simulations on fixed LRU, warehouse ledger and prose routes estimated verification upload reductions of 12.2%, 16.6% and 19.0%, respectively.

| Prompt | Control median tok/s | Adaptive median tok/s | Control drafts accepted | Adaptive drafts accepted |
| --- | ---: | ---: | ---: | ---: |
| LRU cache, 192 outputs | 8.90 | 10.02 | 113/154 | 109/158 |
| Booking calendar, 256 outputs | 10.29 | 12.97 | 155/194 | 147/206 |

The three untraced pairs used identical inputs and alternated order. Generated tokens agreed across repeated runs of each setting and diverged across settings at tokens 5 and 31, respectively. The configurations also read different amounts from disk. The lowest-read control reached 13.91 and 14.35 tok/s on the same prompts. These measurements do not establish a matched speedup.

A restored-slot comparison loaded 65,181 tokens in each setup. Both recovered the expected phrase and completed a synthetic inventory tool round trip, with 65,252 and 65,251 tokens reused on the result turn. The 128-token continuations diverged. Their generation rates were 6.33 and 10.40 tok/s, with 3,388 and 815 MiB of request reads respectively.

### Other changes tested in isolation

| Experiment | Local result |
| --- | --- |
| [DFlash2 copy reduction](https://github.com/ggml-org/llama.cpp/pull/35371) | Both paired runs agreed on output tokens and accepted 113/154 drafts. The closer pair ran at 13.47 and 13.76 tok/s with 81 and 187 MiB of request reads. |
| [Skip bulk mmap prefetch with host experts](https://github.com/ggml-org/llama.cpp/pull/35518) | Both models started with zero bytes resident in the page cache. Each arm used route prefetch, pinned staging and `GOMP_SPINCOUNT=10000`. The control completed in 67.23 and 66.33 s from launch. The candidate took 66.40 and 68.84 s. All outputs matched and accepted 73/105 drafts. |
| 960-token batch, 192-token microbatch | At a matched 190% CPU quota, the 4,117-token prompt ran at 36.43 tok/s with the existing 1,024-token batch and 34.61 tok/s with 960. The runs read 238 and 235 MiB. Only the existing batch recovered the phrase within 12 output tokens. A preliminary run at a higher quota stopped at the thermal guard after reaching 92 C. |

The DFlash2 and mmap changes were built as test libraries. The Vulkan [in-graph cache proposal](https://github.com/ggml-org/llama.cpp/pull/34968) requires GPU-readable host expert buffers. This desktop profile uses pageable host experts.

### Repeat the short comparison

Use the [launcher](README.md) with `MILLRACE_LOAD_MODE=mmap` and `MILLRACE_CACHE_MIB=768`. Enable `MILLRACE_ADAPTIVE_CACHE=1` on the candidate and use a fresh server for every arm. Run `python3 millrace/probe-qwen4.py --output-tokens 192`, then send the `calendar` request from the [exact token fixtures](benchmarks/qwen4-2026-12-27-prompts.json) to the same server's loopback `/completion` endpoint. The fixture file also contains the `prefill_4k` request used in the batch comparison. Record read deltas and compare exact output IDs and draft counts.
