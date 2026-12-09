#!/usr/bin/env python3
"""Smoke test for a running Kimi-K3.1-Pro server: health, chat, streaming, completion, image.

Checks that every request returns tokens, not that the text is right, so it
also works for a layer-truncated model whose output is meaningless.

    python3 utils/smoke_test.py                       # http://127.0.0.1:30000
    python3 utils/smoke_test.py --base-url http://host:30000 --max-tokens 128
"""

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib


def http_json(url: str, payload: dict | None, timeout: float) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode()
    return json.loads(body) if body.strip() else {}


def wait_healthy(base_url: str, wait_seconds: float) -> None:
    deadline = time.time() + wait_seconds
    while True:
        try:
            http_json(f"{base_url}/health", None, timeout=10)
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            if time.time() >= deadline:
                raise SystemExit(f"server at {base_url} is not healthy: {exc}")
            time.sleep(5)


def check_chat(base_url: str, model: str, max_tokens: int, timeout: float) -> str:
    start = time.time()
    reply = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "List three prime numbers and add them up."}
            ],
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
        },
        timeout,
    )
    usage = reply["usage"]
    message = reply["choices"][0]["message"]
    text = (message.get("reasoning_content") or "") + (message.get("content") or "")
    assert usage["completion_tokens"] > 0, f"no completion tokens: {reply}"
    return (
        f"prompt_tokens={usage['prompt_tokens']} "
        f"completion_tokens={usage['completion_tokens']} "
        f"finish={reply['choices'][0]['finish_reason']} "
        f"elapsed={time.time() - start:.2f}s text={text[:80]!r}"
    )


def check_stream(base_url: str, model: str, max_tokens: int, timeout: float) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.time()
    first_token_at = None
    chunks = 0
    completion_tokens = None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[len("data:") :])
            if event.get("usage"):
                completion_tokens = event["usage"]["completion_tokens"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    chunks += 1
                    if first_token_at is None:
                        first_token_at = time.time()
    assert chunks > 0, "stream produced no content chunks"
    elapsed = time.time() - start
    ttft = first_token_at - start
    rate = ""
    if completion_tokens and completion_tokens > 1 and elapsed > ttft:
        rate = f" decode={(completion_tokens - 1) / (elapsed - ttft):.1f} tok/s"
    return (
        f"chunks={chunks} completion_tokens={completion_tokens} "
        f"ttft={ttft:.2f}s elapsed={elapsed:.2f}s{rate}"
    )


def check_completion(base_url: str, model: str, max_tokens: int, timeout: float) -> str:
    reply = http_json(
        f"{base_url}/v1/completions",
        {
            "model": model,
            "prompt": "The capital of France is",
            "max_tokens": max_tokens,
            "temperature": 0,
            "logprobs": 5,
        },
        timeout,
    )
    choice = reply["choices"][0]
    logprobs = choice["logprobs"]["token_logprobs"]
    assert logprobs, f"no logprobs returned: {reply}"
    assert all(lp == lp for lp in logprobs), f"NaN logprob: {logprobs}"
    return (
        f"completion_tokens={reply['usage']['completion_tokens']} "
        f"first_token={choice['logprobs']['tokens'][0]!r} "
        f"first_logprob={logprobs[0]:.4f}"
    )


def png_data_url(size: int = 448) -> str:
    """A red and a blue square on white as a PNG data URL; `size` is a multiple of 4."""
    white, red, blue = b"\xff\xff\xff", b"\xdc\x1e\x1e", b"\x1e\x3c\xdc"
    quarter = size // 4
    plain = white * size
    with_red = white * quarter + red * quarter + white * (2 * quarter)
    with_blue = white * (2 * quarter) + blue * quarter + white * quarter
    rows = (
        [plain] * quarter
        + [with_red] * quarter
        + [with_blue] * quarter
        + [plain] * quarter
    )
    # Every scanline starts with filter type 0 (none).
    raw = b"".join(b"\x00" + row for row in rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(tag + data)
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", checksum)

    # 8-bit RGB (color type 2), no interlace.
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def check_image(base_url: str, model: str, max_tokens: int, timeout: float) -> str:
    reply = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": png_data_url()}},
                        {"type": "text", "text": "Describe the shapes in this image."},
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
        },
        timeout,
    )
    usage = reply["usage"]
    image_tokens = usage["prompt_tokens_details"]["image_tokens"]
    # Zero image tokens means the image was dropped before the vision tower.
    assert image_tokens > 0, f"the prompt carries no image tokens: {usage}"
    assert usage["completion_tokens"] > 0, f"no completion tokens: {reply}"
    return (
        f"prompt_tokens={usage['prompt_tokens']} image_tokens={image_tokens} "
        f"completion_tokens={usage['completion_tokens']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--wait", type=float, default=0.0, help="seconds to wait for /health"
    )
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    wait_healthy(base_url, args.wait)
    model = http_json(f"{base_url}/v1/models", None, timeout=30)["data"][0]["id"]
    print(f"server healthy, model={model}")

    checks = [
        ("chat", check_chat),
        ("chat-stream", check_stream),
        ("completion-logprobs", check_completion),
        ("chat-image", check_image),
    ]
    failed = 0
    for name, check in checks:
        try:
            print(
                f"[PASS] {name}: {check(base_url, model, args.max_tokens, args.timeout)}"
            )
        except Exception as exc:  # keep going so one failure does not hide the others
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
