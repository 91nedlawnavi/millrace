# Millrace V2

This experimental backend targets Qwen4-35B-A3B Q4_K_M with DFlash2 and one 65,536-token slot on the i3-10105F and RX 6500 XT. The eight-token limit below is the size of a verification step. The sequence still has its full context.

## CPU route planner

The [Rust planner](../../ggml/src/ggml-cpu/millrace/routes.rs) groups CPU routes for one layer. Each job contains an expert ID and one or two positions in the verification batch. Device positions carry -1 and create no host work. A third use of the same expert starts a new job. The planner uses fixed arrays and has no dependency on the length of the prefix.

```sh
rustc --edition 2021 --test ggml/src/ggml-cpu/millrace/routes.rs -o build-millrace/test-routes
build-millrace/test-routes
```

The tests include 4,000 randomized masks, all-device and all-shared cases, expert 255, malformed lengths and invalid IDs. A local replay also checked the planner against the [recorded routing workloads](../experiments.md) at 768 MiB and 0.985 CPU share. Reconstructing each input from the job list matched every CPU position, including its original slot.

| Trace | Layer lookups | CPU routes | Jobs | Two-position jobs |
| --- | ---: | ---: | ---: | ---: |
| LRU | 3,120 | 53,545 | 43,053 | 10,492 |
| Warehouse | 3,240 | 53,461 | 43,247 | 10,214 |
| Prose | 3,800 | 52,896 | 42,942 | 9,954 |

Jobs still compute both activations in a pair. The potential saving comes from unpacking their shared weights once. These counts do not measure inference speed.
