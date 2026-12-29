"""Check Qwen4 recall and a synthetic inventory tool round trip in one 64K test slot."""
import argparse
import json
import re
import struct
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener

SERVER = "http://127.0.0.1:18925/"
CLIENT = build_opener(ProxyHandler({}))
WINDOW = 65536
END = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TURN = "<|im_end|>\n<|im_start|>user\n"


def open_request(path, body):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(SERVER + path, data=data, headers={"Content-Type": "application/json"})
    return CLIENT.open(req, timeout=3600)


def request(path, body=None):
    with open_request(path, body) as response:
        return json.load(response)


def tokenize(text):
    return request("tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]


def fresh_prefix():
    intro = ("<|im_start|>user\nThis is a fictional equipment inventory. "
             "The recovery phrase for the North Observatory is COBALT HARBOR 4173. "
             "The recovery phrase for the South Observatory is SILVER MEADOW 8256.\n\n")
    records = "".join(
        f"Record {i:05d}. At station {i % 37:02d}, the technician counted {i % 19 + 11} "
        f"calibration kits. Survey group {i % 13 + 1} reported typical weather and "
        f"marked the work order as {'complete' if i % 7 else 'pending'}.\n"
        for i in range(1800)
    )
    prefix = tokenize(intro + records)[:65181]
    if len(prefix) != 65181:
        raise ValueError("Expected at least 65,181 Qwen4 inventory tokens")
    return prefix


def snapshot_prefix(path):
    with path.open("rb") as source:
        magic, version, count = struct.unpack("<III", source.read(12))
        if (magic, version) != (0x67677371, 4) or not 65000 <= count < WINDOW:
            raise ValueError("Expected a near-64K version 4 llama.cpp sequence snapshot")
        tokens = list(struct.unpack(f"<{count}i", source.read(4 * count)))
    if tokens[0] == -1:
        if tokens[1:3] != [1, count - 4] or tokens[-1] != 0:
            raise ValueError("Expected a text-only server slot")
        tokens = tokens[3:-1]
    if len(tokens) < 65000 or min(tokens) < 0:
        raise ValueError("Invalid inventory prefix")
    return tokens


def restore(path, size):
    saved = request("slots/0?action=restore", {"filename": path.name})
    if saved["n_restored"] != size:
        raise RuntimeError("Restored token count differs from snapshot")


def complete(prompt, budget, min_cache, **options):
    if len(prompt) + budget > WINDOW:
        raise ValueError("Prompt and reply exceed 65,536 tokens")
    start = monotonic()
    body = dict(prompt=prompt, n_predict=budget, temperature=0, cache_prompt=True, **options)
    metrics = {"input_tokens": len(prompt)}
    if body.get("stream"):
        parts = []
        with open_request("completion", body) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                row = json.loads(line[6:])
                if row.get("content"):
                    if not parts:
                        metrics["first_token_seconds"] = monotonic() - start
                    parts.append(row["content"])
                if row.get("stop"):
                    break
            else:
                raise RuntimeError("Stream ended without final timings")
        text = "".join(parts)
    else:
        row = request("completion", body)
        text = row["content"]
    elapsed = monotonic() - start
    times = row["timings"]
    if row["truncated"] or times["cache_n"] < min_cache or times["cache_n"] + times["prompt_n"] != len(prompt):
        raise RuntimeError(f"Unexpected token counts or truncation {times}")
    return text, dict(metrics, wall_seconds=elapsed, timings=times)


def check_boundary(prefix):
    budget = 16
    turn = tokenize(TURN)
    tail = tokenize("\nPrint the South Observatory recovery phrase first, then give a detailed inventory plan in ten steps." + END)
    pad = tokenize("".join(f"Log {i} archived. " for i in range(150)))
    n_pad = WINDOW - budget - len(prefix) - len(turn) - len(tail)
    if not 0 <= n_pad <= len(pad):
        raise ValueError("Inventory snapshot does not fit the boundary check")
    prompt = prefix + turn + pad[:n_pad] + tail
    text, metrics = complete(prompt, budget, len(prefix), stream=True, ignore_eos=True)
    if metrics["timings"]["predicted_n"] != budget or not re.search(r"SILVER\s+MEADOW\s+8\s*2\s*5\s*6", text, re.I):
        raise RuntimeError("Expected the recovery phrase and all 16 tokens at the context limit")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fresh", action="store_true", help="Evaluate the full synthetic inventory from scratch")
    source.add_argument("--snapshot", type=Path, help="Trusted inventory snapshot inside the test server's slot directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recall-only", action="store_true", help="Stop after the 32-token streaming request")
    mode.add_argument("--boundary", action="store_true", help="Fill a restored slot to exactly 65,536 tokens")
    args = parser.parse_args()
    if args.boundary and not args.snapshot:
        parser.error("--boundary requires --snapshot")
    slots = request("slots")
    if len(slots) != 1 or slots[0]["n_ctx"] != WINDOW or slots[0]["is_processing"] or slots[0].get("n_prompt_tokens", 0) or "id_task" in slots[0]:
        raise RuntimeError("Start an empty single-slot 64K test server on port 18925")

    prefix = snapshot_prefix(args.snapshot) if args.snapshot else fresh_prefix()
    summary = {"prefix_tokens": len(prefix), "restored": bool(args.snapshot)}
    if args.boundary:
        restore(args.snapshot, len(prefix))
        summary["boundary"] = check_boundary(prefix)
        print(json.dumps(summary, indent=2))
        return
    recall = tokenize((TURN if args.snapshot else "\nEnd of inventory. ") +
                      "Put the South Observatory recovery phrase at the top, then explain the inventory design "
                      "in ten numbered steps with detailed examples." + END)
    ask = tokenize(TURN + "Call lookup_inventory with the exact North Observatory recovery "
                   "phrase from the beginning of the inventory. Return the JSON object with name and phrase." + END)
    if args.snapshot:
        restore(args.snapshot, len(prefix))
    text, summary["recall"] = complete(prefix + recall, 32, len(prefix) if args.snapshot else 0, stream=True)
    if summary["recall"]["timings"]["predicted_n"] != 32 or not re.search(r"SILVER\s+MEADOW\s+8\s*2\s*5\s*6", text, re.I):
        raise RuntimeError("South Observatory recall failed")
    if args.recall_only:
        print(json.dumps(summary, indent=2))
        return

    if args.snapshot:
        restore(args.snapshot, len(prefix))
    else:
        prefix += recall + tokenize(text)
    schema = {
        "type": "object", "properties": {"name": {"const": "lookup_inventory"}, "phrase": {"type": "string"}},
        "required": ["name", "phrase"], "additionalProperties": False,
    }
    call, summary["call"] = complete(prefix + ask, 64, 65000, json_schema=schema)
    obj = json.loads(call)
    if obj["name"] != "lookup_inventory" or not re.fullmatch(r"COBALT\s+HARBOR\s+4\s*1\s*7\s*3", obj["phrase"], re.I):
        raise RuntimeError("North Observatory tool arguments failed")

    followup = tokenize(call + TURN + 'Tool lookup_inventory returned {"status": "GREEN-271"}. '
                        "Reply with the returned status only." + END)
    reply, summary["result"] = complete(prefix + ask + followup, 64, 65000)
    if "GREEN-271" not in reply:
        raise RuntimeError("Incorrect tool result")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
