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
