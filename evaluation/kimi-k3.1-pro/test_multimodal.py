#!/usr/bin/env python3
"""Smoke test: image + text in, text out, through /v1/chat/completions.

Prints every question with the model's complete answer. The images are in
test_images/ and are sent inline, so neither this script nor the server needs
internet access. They are copies of the public images that SGLang's own vision
tests use: github.com/sgl-project/sgl-test-files (MIT) at commit
676adca0d76ab4d945cab4686ca6a5529ee8f775, directory images/.

  python3 test_multimodal.py                         # BASE_URL or http://127.0.0.1:30000
  python3 test_multimodal.py | tee logs/test_multimodal.log
  python3 test_multimodal.py --reasoning-effort low  # quicker pass
"""

import argparse
import base64
import json
import os
import re
import sys
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path

MIN_IMAGE_TOKENS = 16  # an image that adds fewer prompt tokens was not encoded
IMAGES = Path(__file__).resolve().parent / "test_images"
IRONING = "man_ironing_on_back_of_suv.png"  # a man ironing behind a taxi
LOGO = "sgl_logo.png"  # the letters SGL
PAGE = "ocr-text.png"  # a page headed "SGLang Documentation"

# (name, images, question, regexes the answer must all match, stream)
CASES = [
    ("text_only", [], "What is 17 + 25? Reply with just the number.", [r"\b42\b"], False),
    (
        "single_image",
        [IRONING],
        "Describe this image in a sentence.",
        [r"iron|cloth", r"taxi|cab|suv|car|vehicle"],
        False,
    ),
    (
        "two_images",
        [IRONING, LOGO],
        "I have two very different images. Please describe them.",
        [r"iron|taxi|cab|suv|car|vehicle", r"logo|sgl"],
        False,
    ),
    (
        "ocr",
        [PAGE],
        "Reply with exactly the title at the top of the image.",
        [r"sglang\s+documentation"],
        False,
    ),
    (
        "stream_image",
        [LOGO],
        "Which three letters does this logo show? Reply with just the letters.",
        [r"s\W*g\W*l"],
        True,
    ),
]  # fmt: skip


def image_part(name: str) -> dict:
    data = (IMAGES / name).read_bytes()
    kind = "jpeg" if data[:2] == b"\xff\xd8" else "png"  # IRONING is a JPEG
    url = f"data:image/{kind};base64," + base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def chat(args: argparse.Namespace, images: list, question: str, stream: bool) -> tuple:
    """Return (answer text, reasoning text, usage, number of stream chunks)."""
    content = [image_part(name) for name in images]
    content.append({"type": "text", "text": question})
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": args.max_tokens,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    request = urllib.request.Request(
        args.base_url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        response = urllib.request.urlopen(request, timeout=args.timeout)
    except urllib.error.HTTPError as error:
        # The body says why, e.g. that the server could not decode an image.
        detail = error.read().decode(errors="replace")[:300]
        raise OSError(f"{error}: {detail}") from None
    with response:
        if not stream:
            payload = json.loads(response.read())
            message = payload["choices"][0]["message"]
            reasoning = message.get("reasoning_content") or ""
            return (
                message.get("content") or "",
                reasoning,
                payload.get("usage") or {},
                1,
            )
        text, reasoning, usage, chunks = "", "", {}, 0
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("error"):
                raise ValueError(f"error in the stream: {event['error']}")
            chunks += 1
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                text += delta.get("content") or ""
                reasoning += delta.get("reasoning_content") or ""
        return text, reasoning, usage, chunks


def print_case(verdict: str, images: list, question: str, answer: str) -> None:
    print(verdict)
    print(f"  images: {', '.join(images) or 'none'}")
    print(f"  question: {question}")
    print("  answer:")
    print(textwrap.indent(answer.strip() or "(none)", "    "), flush=True)


def check(
    args: argparse.Namespace,
    name: str,
    images: list,
    question: str,
    expect: list,
    stream: bool,
) -> list:
    """Run one case, print it, and return its problems; an empty list means it passed."""
    started = time.time()
    answer, reasoning, usage, chunks = chat(
        args=args, images=images, question=question, stream=stream
    )
    problems = []
    missing = [p for p in expect if not re.search(p, answer, flags=re.IGNORECASE)]
    if missing:
        problems.append(f"answer does not match {missing}")
    if not usage.get("prompt_tokens"):
        problems.append("no usage.prompt_tokens in the response")
    if stream and chunks < 2:
        problems.append(f"the stream arrived in {chunks} chunk(s)")
    note = ""
    if name == "single_image":
        # The same request without the image must cost clearly fewer prompt tokens.
        text_usage = chat(args=args, images=[], question=question, stream=False)[2]
        image_tokens = usage.get("prompt_tokens", 0) - text_usage.get(
            "prompt_tokens", 0
        )
        note = f" image_tokens={image_tokens}"
        if image_tokens < MIN_IMAGE_TOKENS:
            problems.append(
                "the image added no prompt tokens; the vision path may be skipped"
            )
    print_case(
        verdict=(
            f"[{'FAIL' if problems else 'PASS'}] {name}: "
            f"prompt_tokens={usage.get('prompt_tokens')}{note} "
            f"reasoning_chars={len(reasoning)} {time.time() - started:.1f}s"
        ),
        images=images,
        question=question,
        answer=answer,
    )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:30000")
    )
    parser.add_argument(
        "--model", default="", help="default: first entry of /v1/models"
    )
    parser.add_argument(
        "--reasoning-effort", default="", choices=["", "low", "high", "max"]
    )
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()
    if not args.model:
        with urllib.request.urlopen(
            args.base_url + "/v1/models", timeout=30
        ) as response:
            args.model = json.loads(response.read())["data"][0]["id"]
    failed = []
    for name, images, question, expect, stream in CASES:
        try:
            problems = check(
                args=args,
                name=name,
                images=images,
                question=question,
                expect=expect,
                stream=stream,
            )
        except (OSError, ValueError, KeyError) as error:
            problems = [f"request failed: {error}"]
            print_case(
                verdict=f"[FAIL] {name}", images=images, question=question, answer=""
            )
        for problem in problems:
            print(f"  ! {problem}")
        if problems:
            failed.append(name)
    print(f"test_multimodal: {len(CASES) - len(failed)}/{len(CASES)} cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
