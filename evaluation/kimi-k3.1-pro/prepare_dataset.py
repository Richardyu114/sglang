#!/usr/bin/env python3
"""Prepare the dataset of a run_perf.sh sweep: real requests, laid out to length.

  python3 prepare_dataset.py --out logs/perf/prompts
  python3 prepare_dataset.py --out logs/perf/prompts --isl 32768 --cache 0 90

The text is downloaded once and kept. run_perf.sh calls this at the start of
every run, for the ISL and cache values of that run (seconds), so changing
them needs no preparation by hand.

For every ISL (--isl, in tokens) and every target cache hit (--cache, in % of the
ISL) it writes chat prompts, one {"messages": [...]} object per line, which is
the "openai" dataset of sglang.benchmark.serving:

  isl<ISL>_warmup.jsonl            --warmup prompts that have nothing in common
  isl<ISL>_cache<C>.jsonl          --requests prompts that share their first C% x ISL tokens
  isl<ISL>_cache<C>_prime.jsonl    2 more prompts with the same shared part

The text is the test split of SWE-bench Lite with BM25-retrieved files: 300
requests, each a GitHub issue, source files of its repository and the
instruction to write a patch. The 114 requests about Django are used, so that
everything in a prompt belongs to one code base. A prompt is one of them, laid
out the way requests reach a server that has a code base in its prefix cache:

  files of the repository, the same in every prompt (the shared part)
  the issue of this request
  the files retrieved for this issue, then for the following ones, up to the ISL
  the instruction to write a patch

The shared part holds the files that most issues retrieved and is cut off after
C% x ISL tokens; with C = 0 there is none and a prompt starts with its issue.
After the shared part every prompt goes on with another issue, so the shared
part is all that a server can take from its prefix cache. Lengths are counted
with the tokenizer in --model-path and are exact to a few tokens; the chat
template adds its own tokens on the server. The same arguments give the same
prompts.

The download (16 MB) goes to --corpus; on a host without internet access put
a copy of the file there.
"""

import argparse
import functools
import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

CORPUS = Path(__file__).resolve().parent / "logs/perf/swe_bench_lite_bm25_27k.parquet"
CORPUS_URL = (
    "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite_bm25_27K/resolve/"
    "19519c4a85faf070faaa7055026de59c6c3454d1/data/test-00000-of-00001.parquet"
)
CORPUS_SHA256 = "127f5c3c7358f343d776a3bf7cdf948aafc0cc0c658b6d1d60e7954bd37f4383"
REPO = "django/django"  # the repository with the most requests in the corpus
# A request of the corpus: an introduction, the issue, the files, the instruction.
REQUEST = re.compile(
    r"(.*?)<issue>\n(.*?)\n</issue>\n<code>\n(.*\n)</code>\n(.*)", re.S
)
FILE = re.compile(r"\[start of ([^\n]+)\]\n.*?\n\[end of \1\]\n", re.S)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-path", default="/models/Kimi-K3.1-Pro")
    parser.add_argument("--isl", type=int, nargs="+", default=[32768, 65536, 131072])
    parser.add_argument("--cache", type=int, nargs="+", default=[0, 30, 60, 90])
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    return parser.parse_args()


def load_requests(path: Path) -> list:
    """The requests about REPO. The corpus is downloaded to `path` if it is missing."""
    if not path.exists():
        print(f"downloading {CORPUS_URL} to {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(CORPUS_URL, part)
        part.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CORPUS_SHA256:
        sys.exit(f"ERROR: {path} is not the expected file; delete it and run again")
    table = pd.read_parquet(path, columns=["repo", "text"])
    return list(table[table["repo"] == REPO]["text"])


def encode(tokenizer, text: str) -> list:
    # Kimi's tokenizer: plain text only, nothing in it becomes a control token.
    return tokenizer.encode(text, allow_special_tokens=False)


def parse(tokenizer, text: str) -> dict:
    """A request in its parts: the introduction as text, the others as tokens. Its
    files, the most relevant first, are (path, tokens) pairs."""
    intro, issue, code, instruction = REQUEST.fullmatch(text).groups()
    tokens = functools.partial(encode, tokenizer=tokenizer)
    return {
        "intro": intro,
        "issue": tokens(text=issue + "\n</issue>\n<code>\n"),
        "files": [(f.group(1), tokens(text=f.group(0))) for f in FILE.finditer(code)],
        "instruction": tokens(text="\n</code>\n" + instruction.strip()),
    }


def repository_tokens(tokenizer, requests: list) -> list:
    """What prompts with a shared part start with: the introduction, then the files of
    the repository, those that most issues retrieved first."""
    files = {}
    for request in requests:
        for path, tokens in request["files"]:
            files.setdefault(path, tokens)
    retrieved = Counter(path for request in requests for path, _ in request["files"])
    tokens = encode(tokenizer=tokenizer, text=requests[0]["intro"] + "<code>\n")
    for path in sorted(files, key=lambda path: -retrieved[path]):
        tokens.extend(files[path])
    return tokens


def build(
    tokenizer, requests: list, repository: list, isl: int, shared: int, count: int
) -> list:
    """`count` prompts of `isl` tokens, one per request, whose first `shared` tokens
    are the same."""
    if count > len(requests):
        sys.exit(f"ERROR: {count} prompts wanted, the corpus has {len(requests)}")
    if shared:
        issue_tag = encode(tokenizer=tokenizer, text="\n</code>\n<issue>\n")
        head = repository[: shared - len(issue_tag)] + issue_tag
    else:
        head = encode(tokenizer=tokenizer, text=requests[0]["intro"] + "<issue>\n")
    head_text = tokenizer.decode(head)
    in_head = set(re.findall(r"\[start of ([^\n]+)\]\n", head_text))
    prompts = []
    for number, request in enumerate(requests[:count]):
        room = isl - len(head) - len(request["issue"]) - len(request["instruction"])
        # The files of this request, then those of the following ones; none twice.
        code, seen = [], set(in_head)
        following = requests[number:] + requests[:number]
        for path, tokens in (file for other in following for file in other["files"]):
            if len(code) >= room:
                break
            if path not in seen:
                seen.add(path)
                code.extend(tokens)
        if not 0 < room <= len(code):
            sys.exit(
                f"ERROR: request {number} does not fit {isl} tokens ({shared} shared)"
            )
        body = request["issue"] + code[:room] + request["instruction"]
        prompts.append(head_text + tokenizer.decode(body))
    return prompts


def save(path: Path, prompts: list) -> None:
    with path.open("w") as file:
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            file.write(json.dumps({"messages": messages}) + "\n")


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    texts = load_requests(args.corpus)
    requests = [parse(tokenizer=tokenizer, text=text) for text in texts]
    repository = repository_tokens(tokenizer=tokenizer, requests=requests)
    prompts_of = functools.partial(
        build, tokenizer=tokenizer, requests=requests, repository=repository
    )

    args.out.mkdir(parents=True, exist_ok=True)
    for isl in args.isl:
        prompts = prompts_of(isl=isl, shared=0, count=args.warmup)
        save(path=args.out / f"isl{isl}_warmup.jsonl", prompts=prompts)
        for cache in args.cache:
            name = f"isl{isl}_cache{cache}"
            shared = isl * cache // 100
            # Two more than measured: sent first, they put the shared part into the cache.
            prompts = prompts_of(isl=isl, shared=shared, count=2 + args.requests)
            save(path=args.out / f"{name}_prime.jsonl", prompts=prompts[:2])
            save(path=args.out / f"{name}.jsonl", prompts=prompts[2:])
    print(f"{len(list(args.out.glob('*.jsonl')))} prompt files in {args.out}")


if __name__ == "__main__":
    main()
