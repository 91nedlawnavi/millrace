"""Count CPU placeholders and Vulkan dispatch opportunities on Millrace Qwen4 traces."""

import argparse
from collections import Counter
from pathlib import Path
import runpy

cache = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/moe-cache-tune.py"))


def measure(trace, log, skip_passes):
    layers, used, groups, records = cache["read_trace"](trace)
    if (layers, used) != (40, 8) or not 0 <= skip_passes < len(records) // layers or len(records) % layers:
        raise ValueError("Expected a complete Qwen4 trace with at least one measured pass")

    banks = {}
    for group in groups:
        slots = cache["n_slots_of"](group, 768, used, used)
        bank = cache["ClassLRU"](group.layers, group.n_expert, slots)
        for layer in group.layers:
            banks[layer] = bank, group.expert_bytes

    totals = Counter()
    counts = Counter()
    carry = [0] * layers
    for index, (layer, k, ids) in enumerate(records):
        if layer != index % layers or k != used or len(ids) % k or not 1 <= len(ids) // k <= 8:
            raise ValueError("Expected small batches in layer order")
        bank, expert_bytes = banks[layer]

        def host_count(misses):
            share = round(0.985 * 65536) if bank.n_filled == bank.n_slots else 0
            count, carry[layer] = divmod(misses * share + carry[layer], 65536)
            return count

        fills, cpu = bank.plan(layer, ids, k, used, host_count)
        totals.update(hits=len(set(ids)) - cpu - fills, misses=cpu + fills, cpu=cpu, upload=fills * expert_bytes)
        if index >= skip_passes * layers:
            mask = [bank.slot_map[layer][e] >= bank.n_slots for e in ids]
            counts.update(routes=len(ids), masked=sum(mask), lookups=1, dispatches=len(ids) // k, no_fill=int(fills == 0))

    actual = cache["cache_stats"](log.read_text())
    if any(actual[key] != totals[key] for key in ("hits", "misses", "cpu")) or abs(actual["up_mib"] - totals["upload"] / 2**20) > 0.006:
        raise ValueError("Cache counters differ from the log. Check the trace and the launch profile.")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--skip-passes", type=int, default=2, help="exclude leading traced passes after simulating cache updates")
    args = parser.parse_args()
    counts = measure(args.trace, args.log, args.skip_passes)
    print(dict(counts))
    print(f"CPU placeholder fraction {counts['masked'] / counts['routes']:.2%}")


if __name__ == "__main__":
    main()
