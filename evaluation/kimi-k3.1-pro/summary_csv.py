#!/usr/bin/env python3
"""Collect the results of a run_perf.sh sweep into <run dir>/summary.csv.

  python3 summary_csv.py logs/perf/<time>

One row per finished group, from the result that sglang.benchmark.serving
writes for a run (bench/<group>.jsonl). Its TTFT is the time to the first chunk
with text, reasoning included; its TPOT is (latency - TTFT) / (output tokens - 1);
the cache hit is cached / input tokens as the server reported them.
run_perf.sh calls this when the sweep is done; run it by hand for the groups
finished so far. The table is printed as well.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path


def group_key(result: Path) -> tuple:
    """(ISL, OSL, cache %) of .../isl32768_osl512_cache30.jsonl."""
    return tuple(map(int, re.findall(r"\d+", result.stem)))


def size(tokens: int) -> str:
    """32768 -> 32K, 512 -> 512."""
    return f"{tokens // 1024}K" if tokens % 1024 == 0 else str(tokens)


def row(result: Path) -> dict:
    isl, osl, cache = group_key(result)
    run = json.loads(result.read_text())
    if run["total_output_tokens"] != run["completed"] * osl:
        mean = run["total_output_tokens"] / run["completed"]
        print(
            f"WARNING: {result.stem}: {mean:.0f} output tokens on average",
            file=sys.stderr,
        )
    return {
        "ISL/OSL": f"{size(isl)}/{size(osl)}",
        "目标 cache": f"{cache}%",
        "实际 cache": f"{run['cache_report']['cache_hit_rate_pct']:.1f}%",
        "TTFT mean (s)": f"{run['mean_ttft_ms'] / 1000:.2f}",
        "TTFT P90 (s)": f"{run['p90_ttft_ms'] / 1000:.2f}",
        "TPOT mean (ms)": f"{run['mean_tpot_ms']:.1f}",
        "TPOT P90 (ms)": f"{run['p90_tpot_ms']:.1f}",
        "TPOT P99 (ms)": f"{run['p99_tpot_ms']:.1f}",
        "Output tok/s": f"{run['output_throughput']:.1f}",
        "Total tok/s": f"{run['total_throughput']:.1f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("run_dir", type=Path, help="the OUT of run_perf.sh")
    run_dir = parser.parse_args().run_dir

    results = run_dir.glob("bench/isl*_osl*_cache*.jsonl")
    rows = [row(result) for result in sorted(results, key=group_key)]
    if not rows:
        sys.exit(f"ERROR: no finished group under {run_dir}/bench")
    table = run_dir / "summary.csv"
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sys.stdout.buffer.write(table.read_bytes())


if __name__ == "__main__":
    main()
