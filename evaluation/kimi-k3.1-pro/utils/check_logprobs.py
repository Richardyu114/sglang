#!/usr/bin/env python3
"""Compare two server configurations by their next-token logprobs.

Run "dump" against each server (same model, same truncation), then "diff" the
two files. A layer-truncated model still gives a well-defined distribution, so
this shows whether e.g. the A16W4 MoE path computes the same function as the
BF16 reference path.

    python3 utils/check_logprobs.py dump --out a16w4.json          # server A
    python3 utils/check_logprobs.py dump --out bf16.json           # server B
    python3 utils/check_logprobs.py diff a16w4.json bf16.json

Two dumps of one server differ too (bf16 rounding, atomic scatter order), and a
truncated model's distribution is flat enough for near-tied tokens to swap.
Dump the same server twice and diff the files to see that noise floor.

The prompts are a few tokens long. A DSA layer scores and selects positions
only once a sequence has more than 2048 of them, so pass
``--min-prompt-tokens 6000`` to "dump" to put a document of that length in
front of every prompt and cover the indexer, the top-k and the sparse attention.
"""

import argparse
import json
import os
import sys
import urllib.request

# launch_tp8_server.sh gives the server an admin key, and a server that has one
# wants it on /flush_cache. A server without a key ignores the header.
ADMIN_API_KEY = os.environ.get("SGLANG_ADMIN_API_KEY", "kimi-k31-admin")

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Q: What is 17 * 23?\nA: Let's compute step by step.",
    "In 1969, Apollo 11 landed on the Moon. The commander of the mission was",
    "Translate to Chinese: 'The weather is nice today.'\n",
    "SELECT name, COUNT(*) FROM orders WHERE status = 'paid' GROUP BY",
    "Once upon a time, in a small village by the sea, there lived",
    "The derivative of sin(x) * cos(x) with respect to x is",
]


def post_json(url: str, payload: dict | None, admin: bool = False) -> dict:
    data = b"" if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if admin:
        headers["Authorization"] = f"Bearer {ADMIN_API_KEY}"
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=600) as response:
        body = response.read().decode()
    return json.loads(body) if body.strip().startswith("{") else {}


def filler_document(lines: int) -> str:
    """Numbered records that all differ, so the indexer has distinct keys to rank."""
    return "".join(
        f"Record {i}: station {i * 7 % 97} logged {i * 13 % 1009} units "
        f"at {i * 29 % 211} degrees.\n"
        for i in range(lines)
    )


def document_of(base_url: str, model: str, min_tokens: int) -> str:
    """A filler document of at least ``min_tokens`` tokens; empty for 0."""
    if min_tokens <= 0:
        return ""
    sample_lines = 64
    reply = post_json(
        f"{base_url}/tokenize",
        {"model": model, "prompt": filler_document(sample_lines)},
    )
    tokens_per_line = reply["count"] / sample_lines
    # Later lines carry longer numbers than the sample, so this rounds up.
    return filler_document(int(min_tokens / tokens_per_line) + 1)


def complete(base_url: str, model: str, prompt: str, max_tokens: int, top: int) -> dict:
    # Without the flush a repeated prompt is served from the prefix cache, and its
    # first token comes from a one-token forward instead of a full prefill.
    post_json(f"{base_url}/flush_cache", None, admin=True)
    reply = post_json(
        f"{base_url}/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "logprobs": top,
        },
    )
    logprobs = reply["choices"][0]["logprobs"]
    return {
        "prompt": prompt,
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "tokens": logprobs["tokens"],
        "token_logprobs": logprobs["token_logprobs"],
        "top_logprobs": logprobs["top_logprobs"],
    }


def dump(args) -> int:
    base_url = args.base_url.rstrip("/")
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=30) as response:
        model = json.loads(response.read().decode())["data"][0]["id"]
    document = document_of(base_url, model, args.min_prompt_tokens)
    # The first token comes from prefill and the rest from decode steps.
    records = [
        complete(base_url, model, document + prompt, args.max_tokens, args.top)
        for prompt in PROMPTS
    ]
    with open(args.out, "w") as f:
        json.dump({"model": model, "records": records}, f, indent=1)
    for record in records:
        print(
            f"{record['prompt'][-40:]!r:44} {record['prompt_tokens']:6d} tokens "
            f"-> {''.join(record['tokens'])[:60]!r}"
        )
    print(f"wrote {args.out}")
    return 0


def agreed_prefix(tokens_a: list, tokens_b: list) -> int:
    agree = 0
    for token_a, token_b in zip(tokens_a, tokens_b):
        if token_a != token_b:
            break
        agree += 1
    return agree


def diff(args) -> int:
    with open(args.a) as f:
        a = json.load(f)["records"]
    with open(args.b) as f:
        b = json.load(f)["records"]
    assert [r["prompt"] for r in a] == [r["prompt"] for r in b], "prompt sets differ"

    failures = 0
    worst_delta = 0.0
    deltas_all = []
    same_top1 = 0
    for ra, rb in zip(a, b):
        top_a, top_b = ra["top_logprobs"][0], rb["top_logprobs"][0]
        shared = top_a.keys() & top_b.keys()
        deltas = [abs(top_a[t] - top_b[t]) for t in shared]
        delta = max(deltas, default=float("inf"))
        deltas_all += deltas
        worst_delta = max(worst_delta, delta)
        # Near-tied tokens may swap ranks, so require each side's best token to be
        # among the other side's top tokens rather than to be its best one.
        best_a, best_b = ra["tokens"][0], rb["tokens"][0]
        same_top1 += best_a == best_b
        ok = best_a in top_b and best_b in top_a
        failures += not ok
        agree = agreed_prefix(ra["tokens"], rb["tokens"])
        print(
            f"{ra['prompt'][-36:]!r:40} {'ok  ' if ok else 'FAIL'} "
            f"shared_top={len(shared)}/{len(top_a)} max|dlogprob|={delta:.4f} "
            f"top1={'same' if best_a == best_b else 'swapped'} "
            f"greedy_agree={agree}/{len(ra['tokens'])}"
        )

    mean_delta = sum(deltas_all) / len(deltas_all) if deltas_all else float("inf")
    print(
        f"\nfirst token (prefill): same top-1 on {same_top1}/{len(a)} prompts, "
        f"{failures} prompt(s) whose best token the other side does not rank on top; "
        f"|dlogprob| over shared top tokens: mean {mean_delta:.4f} "
        f"(limit {args.max_mean_delta}), max {worst_delta:.4f}"
    )
    ok = not failures and mean_delta <= args.max_mean_delta
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_dump = sub.add_parser("dump", help="query a server and save tokens + logprobs")
    p_dump.add_argument("--base-url", default="http://127.0.0.1:30000")
    p_dump.add_argument("--out", required=True)
    p_dump.add_argument("--max-tokens", type=int, default=16)
    p_dump.add_argument("--top", type=int, default=5)
    p_dump.add_argument(
        "--min-prompt-tokens",
        type=int,
        default=0,
        help="put a filler document of at least this many tokens in front of every prompt",
    )
    p_dump.set_defaults(func=dump)
    p_diff = sub.add_parser("diff", help="compare two dump files")
    p_diff.add_argument("a")
    p_diff.add_argument("b")
    # Two dumps of one 12-layer server measured a mean of 0.04 and a max of 0.32.
    p_diff.add_argument(
        "--max-mean-delta",
        type=float,
        default=0.25,
        help="largest allowed mean first-token logprob gap on tokens both servers rank on top",
    )
    p_diff.set_defaults(func=diff)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
