"""Replay a fixed Qwen4 request against the local Millrace launcher."""

import argparse
import json
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener


PROMPT_TOKENS = [
    248045, 846, 198, 7734, 264, 4434, 11, 30917, 12654, 7873, 314, 449, 436,
    34810, 6297, 440, 615, 11, 2113, 11, 75555, 11, 264, 10278, 1103, 11,
    321, 264, 2526, 19298, 15705, 13, 8984, 1970, 1132, 13, 248046, 198,
    248045, 74455, 198, 248068, 271, 248069, 271,
]
OPENER = build_opener(ProxyHandler({}))


def prompt_tokens(task):
    if task == "lru":
        return PROMPT_TOKENS
    path = Path(__file__).parent / "benchmarks" / "qwen4-2026-12-27-prompts.json"
    fixtures = json.loads(path.read_text())
    if task == "prefill-384":
        tokens = fixtures["prefill_4k"]["prompt"]
        return tokens[:368] + tokens[-16:]
    return fixtures[task]["prompt"]


def request(route, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(
        f"http://127.0.0.1:18925/{route}",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(req, timeout=600 if body else 10) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("lru", "calendar", "prefill-384"), default="lru")
    parser.add_argument("--output-tokens", type=int, choices=range(1, 257), metavar="1..256")
    args = parser.parse_args()
    tokens = prompt_tokens(args.task)
    if args.output_tokens is None:
        args.output_tokens = 12 if args.task == "prefill-384" else 256

    if request("health")["status"] != "ok":
        raise RuntimeError("Wait for the local server to finish loading.")
    context = request("props")["default_generation_settings"]["n_ctx"]
    if context != 65536:
        raise RuntimeError(f"Expected a 65,536-token slot, got {context}.")

    started = monotonic()
    result = request("completion", {
        "prompt": tokens,
        "n_predict": args.output_tokens,
        "temperature": 0,
        "cache_prompt": False,
        "return_tokens": True,
    })
    elapsed = monotonic() - started
    timings = result["timings"]
    if (result["truncated"] or timings["prompt_n"] != len(tokens)
            or timings["predicted_n"] != args.output_tokens or len(result["tokens"]) != args.output_tokens):
        raise RuntimeError(f"Unexpected completion counts or truncation: {timings}")

    print(json.dumps({
        "context": context,
        "prompt_tokens": tokens,
        "output_tokens": result["tokens"],
        "text": result["content"],
        "timings": timings,
        "wall_seconds": elapsed,
    }, indent=2))


if __name__ == "__main__":
    main()
