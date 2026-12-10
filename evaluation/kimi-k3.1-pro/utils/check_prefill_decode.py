#!/usr/bin/env python3
"""Prefill-vs-decode logprob consistency against a running server.

Every generated token is scored twice: as a decode output logprob, then as a
prefill input logprob of the same text. The two paths run different kernels
(recurrent vs chunked KDA, dense/sparse DSA decode vs sparse DSA prefill, MoE at
M=1 vs M=thousands), so agreement checks the kernels against each other and the
cache restore against a recomputed prefix. A layer-truncated model works too.

Requests and prompts (LongBench V2) come from sglang.test.kl_test_utils, the
harness behind SGLang's KL consistency tests.

    python3 utils/check_prefill_decode.py                       # all three modes
    python3 utils/check_prefill_decode.py --modes match --max-samples 32 --max-new-tokens 512
"""

import argparse
import json
import os
import random
import sys
import urllib.request

import numpy as np
import requests

from sglang.test import kl_test_utils

MODES = {
    "match": kl_test_utils.test_input_output_logprobs_match_helper,
    "prefill_cache_hit": kl_test_utils.test_input_output_logprobs_match_prefill_cache_hit_helper,
    "decode_cache_hit": kl_test_utils.test_input_output_logprobs_match_decode_cache_hit_helper,
}

# launch_tp8_server.sh gives the server an admin key, and a server that has one
# wants it on /flush_cache. A server without a key ignores the header.
ADMIN_API_KEY = os.environ.get("SGLANG_ADMIN_API_KEY", "kimi-k31-admin")

_reports = []


def _flush_cache(base_url, timeout_s=30):
    """Stands in for kl_test_utils._flush_cache, which sends no admin key."""
    response = requests.post(
        base_url + "/flush_cache",
        params={"timeout": timeout_s},
        headers={"Authorization": f"Bearer {ADMIN_API_KEY}"},
        timeout=timeout_s + 10,
    )
    response.raise_for_status()


def _record_report(input_logprobs, output_logprobs, thresholds, model_name, test_name):
    """Stands in for kl_test_utils.compare_kl_divergence: same estimator, plus tail stats."""
    kl_per_prompt = []
    deltas = []
    for input_logprob, output_logprob in zip(input_logprobs, output_logprobs):
        logr = np.array(input_logprob) - np.array(output_logprob)
        kl_per_prompt.append(float(np.mean(np.exp(logr) - 1 - logr)))
        deltas.append(np.abs(logr))
    delta = np.concatenate(deltas)
    _reports.append(
        {
            "test": test_name,
            "prompts": len(kl_per_prompt),
            "tokens": int(delta.size),
            "avg_kl_div": float(np.mean(kl_per_prompt)),
            "max_kl_div": float(np.max(kl_per_prompt)),
            "max_abs_dlogprob": float(delta.max()),
            "frac_abs_dlogprob_gt_0.1": float((delta > 0.1).mean()),
            "frac_abs_dlogprob_gt_1.0": float((delta > 1.0).mean()),
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--modes", nargs="*", default=list(MODES), choices=list(MODES))
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--max-kl",
        type=float,
        default=None,
        help="fail when a mode's avg_kl_div exceeds this; unset only reports",
    )
    parser.add_argument("--out", default=None, help="write the report as JSON")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=30) as response:
        model = json.loads(response.read().decode())["data"][0]["id"]
    # get_input_ids draws each prompt's truncation length; fix it for the first download.
    random.seed(0)
    kl_test_utils.compare_kl_divergence = _record_report
    kl_test_utils._flush_cache = _flush_cache

    for mode in args.modes:
        MODES[mode](
            base_url=base_url,
            ACC_THRESHOLDS={},
            model_name=model,
            max_samples=args.max_samples,
            max_new_tokens=args.max_new_tokens,
            trust_remote_code=True,
        )

    print(
        "\n| mode | prompts | tokens | avg KL | max KL | max abs dlogprob | >0.1 | >1.0 |"
    )
    print("|:---|---:|---:|---:|---:|---:|---:|---:|")
    for mode, report in zip(args.modes, _reports):
        print(
            f"| {mode} | {report['prompts']} | {report['tokens']} "
            f"| {report['avg_kl_div']:.3e} | {report['max_kl_div']:.3e} "
            f"| {report['max_abs_dlogprob']:.4f} "
            f"| {report['frac_abs_dlogprob_gt_0.1']:.2%} "
            f"| {report['frac_abs_dlogprob_gt_1.0']:.2%} |"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"model": model, "reports": _reports}, f, indent=1)

    if len(_reports) != len(args.modes):
        print("RESULT: FAIL (a mode was skipped; is the radix cache disabled?)")
        return 1
    if args.max_kl is None:
        return 0
    ok = all(report["avg_kl_div"] <= args.max_kl for report in _reports)
    print("RESULT:", "PASS" if ok else "FAIL", f"(avg KL limit {args.max_kl})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
