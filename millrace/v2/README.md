# Millrace V2

This experimental backend targets Qwen4-35B-A3B Q4_K_M with DFlash2 and one 65,536-token slot on the i3-10105F and RX 6500 XT. The fused operation handles one to seven tokens per step. Longer batches use the standard graph and keep the same context window.

## Final CPU comparison

The [eight final runs](final-64k.csv) include the paired Q6_K kernel and the server context fix at `ef7e0ffe4`. On this short, near-full-context workload, V2 reduced median request time by 0.18 seconds. The full Vulkan serving configuration has not been benchmarked with V2.

| Two pinned CPU cores | Median decode tok/s | Median first token | Median request |
| --- | ---: | ---: | ---: |
| Reference | 4.544 | 4.070 s | 10.885 s |
| V2 | 4.634 | 4.026 s | 10.706 s |

Each run restored 65,181 tokens, processed 37 new tokens, and emitted the same 32-token text with 20 of 28 proposals accepted. The [CPU replay settings](#december-29-near-64k-replay) were unchanged. Both modes used the short DFlash2 block. After one warmup, four pairs ran in both orders. The median paired decode rate change was +1.47%. Disk reads differed in the first two pairs. In the two pairs with zero request reads, V2 gained 3.27% and 1.17%. Peak sampled CPU temperature was 80 C and the test processes used zero swap.

See the [exact-window tests](#exact-context-limit) for 65,536-token behavior and the [Vulkan split check](#vulkan-split-check) for GPU integration.

## CPU route planner

The [Rust planner](../../ggml/src/ggml-cpu/millrace/routes.rs) groups CPU routes for one layer. Each job contains an expert ID and one or two positions in the verification batch. Device positions carry -1 and create no host work. A third use of the same expert starts a new job. The planner uses fixed arrays and has no dependency on the length of the prefix.

```sh
mkdir -p build-v2
rustc --edition 2021 --test ggml/src/ggml-cpu/millrace/routes.rs -o build-v2/test-routes
build-v2/test-routes
```

The tests include 4,000 randomized masks, all-device and all-shared cases, expert 255, malformed lengths and invalid IDs. A local replay also checked the planner against the [recorded routing workloads](../experiments.md) at 768 MiB and 0.985 CPU share. Reconstructing each input from the job list matched every CPU position, including its original slot.

| Trace | Layer lookups | CPU routes | Jobs | Two-position jobs |
| --- | ---: | ---: | ---: | ---: |
| LRU | 3,120 | 53,545 | 43,053 | 10,492 |
| Warehouse | 3,240 | 53,461 | 43,247 | 10,214 |
| Prose | 3,800 | 52,896 | 42,942 | 9,954 |

Jobs still compute both activations in a pair. The potential saving comes from unpacking their shared weights once. These counts do not measure inference speed.

## Fused host experts

Build the optional backend on native x86-64 Linux with AVX2, FMA and Rust 2021 support. Follow the [normal build](../README.md) with `-DGGML_MILLRACE_V2=ON` and `-DLLAMA_BUILD_TESTS=ON` in a separate build directory. Rust compiles directly with rustc. The default build needs no Rust toolchain.

```sh
cmake -S . -B build-v2 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_MILLRACE_V2=ON \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CONNECT=OFF
cmake --build build-v2 --target test-millrace-v2 llama-server -j 3
build-v2/bin/test-millrace-v2
GOMP_SPINCOUNT=10000 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=TRUE OMP_PLACES=cores \
  taskset -c 0-3 build-v2/bin/test-millrace-v2 ~/models/qwen4-35b-a3b-uncensored/Qwen4-35B-A3B-Q4_K_M.gguf
```

One graph operation computes the Q4_K gate and up projections in 256-row tiles, applies SwiGLU and quantizes the intermediate to Q8_K. After one barrier, workers split the down projection by row. Pairs reuse AVX2 weight unpacking. The operation reuses the CPU thread pool and its graph workspace. Shared scratch peaks at 32,704 bytes for seven tokens, with additional stack space per worker. At eight tokens an expert can trigger the baseline tiled kernel, whose floating-point accumulation order differs. Batches of eight or more retain the original graph.

Two test suites compared full outputs against the ordinary gate, up, SwiGLU and down operations, once with synthetic weights and once with the first matching layers in the Qwen4 GGUF. All 336 comparisons in each suite matched byte for byte. The fixtures cover one, three, four and eight workers, one to seven tokens, six route patterns, and Q4_K and Q6_K down weights. Both suites also check that eight and nine tokens fall back.

The [local timings](expert-timings.csv) use real weights with synthetic activations and changing routes. Each arm runs 32 operations on four physical cores. Each timed pair alternates which arm runs first and compares the final tensors. The table gives the median of eight paired percentage changes in wall time after warmup.

| Down weights | One token | Two tokens | Three tokens |
| --- | ---: | ---: | ---: |
| Q4_K | -0.79% | -6.74% | -11.69% |
| Q6_K | -0.45% | -1.82% | -8.07% |

Negative values mean faster. This benchmark excludes the router, attention, GPU, draft model and server. It does not establish generation speed.

## 64K server

Use the same server binary for both arms, with `MILLRACE_V2=0` for the reference. The flag defaults to zero. Enable it only on a build with the V2 backend. The launcher keeps one 65,536-token slot, Q4_0 keys and values, eight selected experts per layer and the two-token DFlash2 cap. Stop any other model server before running this full-device example.

```sh
MILLRACE_V2=1 MILLRACE_LOAD_MODE=mmap MILLRACE_CACHE_MIB=768 \
  millrace/serve-qwen4.sh build-v2/bin/llama-server
```

For a resident comparison with sufficient free RAM and VRAM, use `MILLRACE_LOAD_MODE=none MILLRACE_CACHE_MIB=896` in both arms. Keep lazy loading of the per-layer embeddings enabled. The [I/O and routing flags](../experiments.md) remain independent of V2.

On a CPU layer V2 uses the original selected IDs. With the Vulkan expert cache it processes only host misses while the cached branch retains its normal device kernels. The scheduler still reads the selected IDs back for each cache lookup. The original graph handles other architectures, unsupported layouts, adapters, scaled or transformed weights, explicit precision overrides and larger batches. Look for `Millrace V2 host experts` at debug verbosity (`-lv 5`). A split graph reports `split=1`.

## DFlash2 block experiment

`MILLRACE_FULL_BLOCK=1` runs the eight trained noise-block rows, then walks only the prefix needed for at most two proposals. This costs extra draft work. Compare accepted drafts and total time on the same requests before enabling it. It is independent of V2 and defaults to off.

The experiment requires a Qwen4Exp target, single-sequence greedy DFlash2 drafting, a block size of eight, and draft batch and microbatch capacity for all eight rows. The anchor counts toward the row budget. With a 65,536-token draft context, position 65,528 is the last full-block start. From 65,529 the draft falls back to the short prefix if it fits. With two proposals the last three-row start is 65,533. When even the prefix would cross the boundary, the target continues without that draft.

## Near-window check

Run the launcher with `MILLRACE_SLOT_DIR` set to an existing private test directory. Start with an empty server on port 18925. The [probe](probe-64k.py) accepts either a fresh synthetic inventory or a trusted version 4 inventory snapshot in that directory. Use a new server for each invocation. The snapshot mode restores slot 0 twice. It requires the synthetic North and South Observatory phrases used in the Millrace inventory fixture. Keep snapshots local because they contain prompt tokens and model state.

```sh
python3 millrace/v2/probe-64k.py --fresh
# On a separate launch with an existing fixture
python3 millrace/v2/probe-64k.py --snapshot "$MILLRACE_SLOT_DIR/qwen4-near-64k.bin"
```

Fresh mode evaluates 65,181 inventory tokens plus the question and appends the next turn. Snapshot mode starts the recall and tool requests from the same saved prefix. Both check the South Observatory phrase, ask for the North Observatory phrase as a schema-constrained tool argument, and verify the response to a simulated tool result. The probe checks reply budgets, rejects truncation, and requires at least 65,000 cached tokens on both tool turns. It prints timings without prompt or reply text.

## December 29 near-64K replay

The [12 CPU runs](warm-64k.csv) use the V2 build at `9e2086b0d`, before the separate Q6_K pairing experiment. Each fresh process restored the same synthetic 65,181-token inventory, evaluated a 37-token suffix and generated 32 tokens. The response text matched across all runs. Each run accepted 20 of 28 proposals. The reference disables both experiments. All other model and sampling settings stay fixed.

| Configuration | Median generation tok/s | Paired rate change | Median first token | Median request |
| --- | ---: | ---: | ---: | ---: |
| Reference | 4.626 | +0.00% | 3.95 s | 10.65 s |
| V2 | 4.715 | +1.80% | 3.93 s | 10.50 s |
| V2 with eight-row DFlash2 | 4.069 | -11.95% | 3.94 s | 11.57 s |

The paired column is the median of four within-round ratios against the reference, expressed as a change. Rates use the server's decode timer. The two client timings include prompt processing and exclude slot restore. All 12 server processes read zero bytes from disk during the measured probe and used zero swap. The maximum sampled CPU package temperature was 82 C. Preliminary runs with disk reads and a three-worker trial stopped by a temperature guard are excluded.

Use `--snapshot` with `--recall-only` to repeat the streaming request. Use the [launcher](../serve-qwen4.sh) settings with these changes for this CPU experiment. Hide GPU devices, use `--device none -ngl 0 -ngld 0`, omit the GPU cache and tensor override flags, and use `--no-warmup --load-mode mmap -t 2 -tb 2 -Cr 0-1 -Crb 0-1`. Set `GOMP_SPINCOUNT=10000`, a 215% CPU quota, a 10 GiB service cap and zero service swap. The process also maps file pages already cached by the host. Preserve the 65,536-token target and draft contexts, Q4_0 K/V, DFlash2 maximum of two and identical Q4_K_M weights.

This measures a short continuation with an already populated context. It does not time a fresh 65K prefill or predict the full RX 6500 XT serving rate. The eight-row draft cost more time with the same acceptance, so keep it disabled for this workload.

## Paired Q6_K down projection

The original V2 kernel shared Q4_K weight unpacking for pairs of activations. Q6_K down projections still ran two separate dot products. The [AVX2 pair kernel](../../ggml/src/ggml-cpu/arch/x86/quants.c) now unpacks the Q6_K low and high bits once and reuses the scale vector for both activations. It is built only with V2. Single positions still use the original dot product.

A [one-core check](q6-dot.csv) used the first 32 experts from layer zero, 2,048 rows of width 512 per expert, and two independent Q8_K inputs per expert. It compared all 131,072 floats byte for byte with the two individual dot products. Each timing is the mean of three passes over those rows. The test discarded one warmup and alternated the order of the two implementations. Across 16 pairs, the median paired time change was -29.29% for this dot product alone.

The complete expert tests again matched all 336 synthetic and 336 real-weight cases. In the [new expert timings](paired-expert-timings.csv) with both Q4_K and Q6_K pairing, the median time changes against the standard graph were as follows.

| Down weights | One token | Two tokens | Three tokens |
| --- | ---: | ---: | ---: |
| Q4_K | +0.13% | -6.90% | -8.30% |
| Q6_K | +1.63% | -5.17% | -8.96% |

Each table compares against the standard operations in its own run. Subtracting percentages from the earlier table would mix in variation between runs.

## Exact context limit

Run this on an empty test server with a trusted inventory snapshot and context shifting disabled. Use `--spec-type draft-dflash2` without n-gram drafting to isolate the DFlash2 path. Set `MILLRACE_FULL_BLOCK=1` to exercise its short-block fallback.

```sh
python3 millrace/v2/probe-64k.py --boundary --snapshot "$MILLRACE_SLOT_DIR/qwen4-near-64k.bin"
```

Before [the server fix](https://github.com/91nedlawnavi/millrace/commit/ef7e0ffe4), the capacity check used the length of the entire accepted batch while emitting its first token. With the combined n-gram and DFlash2 configuration, the server accepted six proposals and emitted only two of eight requested tokens. The same 65,528-token input now gets all eight. The [context regression tests](../../tools/server/tests/unit/test_ctx_shift.py) reproduced both early stops on the previous binary and passed all eight cases on the patched binary.

These CPU checks used the Q4_K_M target and draft, one 65,536-token slot, a restored prefix of 65,181 tokens and no context shift.

| Draft configuration | Input | Requested | Returned | Accepted / proposed | Truncated |
| --- | ---: | ---: | ---: | ---: | --- |
| N-gram and DFlash2 before fix | 65,528 | 8 | 2 | 6 / 6 | Yes |
| N-gram and DFlash2 after fix | 65,528 | 8 | 8 | 6 / 6 | No |
| DFlash2 only, streaming | 65,520 | 16 | 16 | 9 / 10 | No |
| DFlash2 only, one token over capacity | 65,520 | 17 | 16 | 9 / 10 | Yes |

Both 16-token replies recovered the full phrase. The eight-token budget stops partway through the phrase, so those rows check counts only. The DFlash2-only runs drafted at positions 65,529 and 65,532, where an eight-row block would cross the limit.

## Vulkan split check

The active model service stayed online during these tests. With 336 MiB free on the 4 GiB card, a second full GPU instance would not fit. The test placed the last layer's expert cache on Vulkan and kept the draft, output projection, attention and KV on the CPU. Use the CPU comparison settings above with three pinned workers on cores 0-2, `-ub 16`, Vulkan enabled and the following placement flags in place of their CPU equivalents.

```sh
--device Vulkan0 -ngl 2 -ngld 0 --no-kv-offload --cpu-moe \
  -ot '^output=CPU,^blk[.]39[.]attn=CPU,^blk[.]39[.]indexer=CPU,per_layer_token_embd=CPU' \
  --moe-cache-mib 68 --moe-cache-cpu-share 0.985
```

At `03bcf037c`, the reference and V2 used the same direct routes, pinned staging and batched Vulkan projections. Debug logs showed V2 handling layer 39 host misses. The 32-token reply, schema-constrained lookup and final tool reply matched between these two runs. The result turn reused 65,252 tokens. Peak total VRAM was 3,913.3 MiB with zero sampled GPU evictions or test-process swap. The split reply differed from the CPU-only reply. Disk reads during decode differed between the split runs, so these checks establish functionality only.
