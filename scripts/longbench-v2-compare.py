#!/usr/bin/env python3
"""Compare longbench-v2-bench.py runs side by side, e.g. a GPU and a Trainium2 release.

Each run is a results folder (results/longbench-v2/<run id>) or its S3 copy
(s3://<bucket>/benchmarks/longbench-v2/<release>/<ts>/). Writes compare.md:
  - the setup of each run (hardware, price, vLLM settings, benchmark arguments),
    with a warning where benchmark arguments differ (then the numbers don't compare)
  - per concurrency level: throughput, latency, SLA, cost, server and device metrics,
    and each run against the first as a ratio
  - the best goodput (requests/s within the SLA) of each run
  - answer agreement: how often two runs answer the same question the same way

Usage:
  scripts/longbench-v2-compare.py <run> <run> [...] [--out compare.md]
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# Benchmark arguments that must match for the runs to compare.
SAME_ARGS = ("dataset", "seed", "max_input_tokens", "max_tokens", "temperature", "reasoning_effort",
             "ignore_eos", "duration", "num_requests", "min_requests", "slo_ttft_ms", "slo_tpot_ms")

# (column, title, decimals, higher is better)
METRICS = [
    ("request_throughput", "req/s", 2, True),
    ("request_throughput_per_device", "req/s per device", 2, True),
    ("goodput_rps", "goodput req/s (within SLA)", 2, True),
    ("output_throughput", "output tok/s", 1, True),
    ("total_token_throughput", "total tok/s", 0, True),
    ("median_ttft_ms", "TTFT p50 ms", 0, False),
    ("p90_ttft_ms", "TTFT p90 ms", 0, False),
    ("p99_ttft_ms", "TTFT p99 ms", 0, False),
    ("median_tpot_ms", "TPOT p50 ms", 1, False),
    ("p90_tpot_ms", "TPOT p90 ms", 1, False),
    ("median_itl_ms", "ITL p50 ms", 1, False),
    ("p99_itl_ms", "ITL p99 ms", 0, False),
    ("median_e2el_ms", "E2E p50 ms", 0, False),
    ("p90_e2el_ms", "E2E p90 ms", 0, False),
    ("within_slo_pct", "within SLA %", 1, True),
    ("usd_per_1k_requests", "$/1k requests", 2, False),
    ("usd_per_1m_total_tokens", "$/1M total tokens", 3, False),
    ("usd_per_1m_output", "$/1M output tokens", 2, False),
    ("srv_mean_queue_ms", "server queue ms", 0, False),
    ("srv_mean_prefill_ms", "server prefill ms", 0, False),
    ("srv_mean_decode_ms", "server decode ms", 0, False),
    ("srv_mean_running", "running (batch)", 1, None),
    ("srv_max_kv_cache_pct", "KV cache max %", 1, None),
    ("srv_preemptions", "preemptions", 0, False),
    ("hw_util_pct", "device util %", 1, None),
    ("hw_power_w", "power W", 0, None),
    ("total_tokens_per_joule", "total tok/J", 2, True),
    ("answered_pct", "answered %", 1, True),
    ("accuracy_pct", "accuracy %", 1, True),
]


def fetch(src, tmp):
    if not src.startswith("s3://"):
        return Path(src)
    dst = Path(tmp) / str(abs(hash(src)))
    subprocess.run(["aws", "s3", "cp", "--recursive", "--no-progress", "--exclude", "*",
                    "--include", "config.json", "--include", "summary.csv", "--include", "c*/requests.jsonl",
                    src.rstrip("/") + "/", str(dst)], check=True)
    return dst


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path):
    config = json.loads((path / "config.json").read_text())
    with open(path / "summary.csv", newline="") as f:
        levels = {int(r["concurrency"]): {k: num(v) for k, v in r.items()} for r in csv.DictReader(f)}
    answers = {}
    for req_file in sorted(path.glob("c*/requests.jsonl")):
        with open(req_file) as f:
            for line in f:
                r = json.loads(line)
                if r.get("phase", "measured") == "measured" and not r["error"]:
                    answers.setdefault(r["id"], (r["predicted"], r["gold"]))  # first answer per question
    dep = config.get("deployment") or {}
    values, node, pod = dep.get("values") or {}, dep.get("node") or {}, dep.get("pod") or {}
    args = config["args"]
    vllm_args = " ".join(a for a in (pod.get("args") or []) if a.startswith("--")) or "-"
    setup = {
        "label": config.get("label") or args.get("label") or path.name,
        "hardware": values.get("hardware") or "-",
        "instance type": node.get("instance_type") or "-",
        "devices": args.get("devices"),
        "$/device-hr": args.get("device_hourly_usd"),
        "capacity": node.get("capacity_type") or "-",
        "image": pod.get("image") or "-",
        "vLLM version": config.get("server_version") or "-",
        "max_model_len": config.get("max_model_len"),
        "vLLM args": vllm_args,
        "KV cache config": json.dumps(config.get("server_cache_config")) if config.get("server_cache_config") else "-",
        "prompt tokens (mean)": round(config["prompt_tokens"]["mean"]),
        "run": config["run_id"],
    }
    return {"label": setup["label"], "args": args, "setup": setup, "levels": levels, "answers": answers}


def fmt(v, d):
    return "-" if v is None else f"{v:,.{d}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", help="results folders or s3:// prefixes; the first is the baseline")
    p.add_argument("--out", default="compare.md")
    a = p.parse_args()
    if len(a.runs) < 2:
        sys.exit("Give two runs or more")
    with tempfile.TemporaryDirectory() as tmp:
        runs = [load(fetch(src, tmp)) for src in a.runs]
    base = runs[0]
    lines = [f"# LongBench v2: {' vs '.join(r['label'] for r in runs)}", "", "## Setup", "",
             "| | " + " | ".join(r["label"] for r in runs) + " |", "|---|" + "---|" * len(runs)]
    for key in base["setup"]:
        lines.append(f"| {key} | " + " | ".join(str(r["setup"][key]).replace("|", "\\|") for r in runs) + " |")

    diffs = [k for k in SAME_ARGS if len({json.dumps(r["args"].get(k)) for r in runs}) > 1]
    lines += ["", "Benchmark arguments: " + ", ".join(f"{k}={base['args'].get(k)}" for k in SAME_ARGS) + "."]
    if diffs:
        lines.append("**WARNING: these differ between runs, so the numbers don't compare: "
                     + "; ".join(f"{k}: " + " vs ".join(str(r['args'].get(k)) for r in runs) for k in diffs) + "**")

    levels = sorted(set().union(*(r["levels"] for r in runs)))
    ratio_head = "".join(f" | {r['label']} / {base['label']}" for r in runs[1:])
    for col, title, d, higher in METRICS:
        if all(r["levels"].get(c, {}).get(col) is None for r in runs for c in levels):
            continue
        lines += ["", f"## {title}" + ("" if higher is None else " (higher is better)" if higher else " (lower is better)"), "",
                  "| conc | " + " | ".join(r["label"] for r in runs) + ratio_head + " |",
                  "|---|" + "---|" * (2 * len(runs) - 1)]
        for c in levels:
            vals = [r["levels"].get(c, {}).get(col) for r in runs]
            ratios = [f"{v / vals[0]:.2f}x" if v is not None and vals[0] else "-" for v in vals[1:]]
            lines.append(f"| {c} | " + " | ".join(fmt(v, d) for v in vals) + "".join(f" | {x}" for x in ratios) + " |")

    lines += ["", "## Best goodput (requests/s within the SLA, over all levels)", "",
              "| run | goodput req/s | at concurrency | per device | $/1k requests there |", "|---|---|---|---|---|"]
    for r in runs:
        best = max(r["levels"].values(), key=lambda s: s.get("goodput_rps") or 0)
        devices = r["args"].get("devices") or 1
        lines.append(f"| {r['label']} | {fmt(best.get('goodput_rps'), 2)} | {int(best['concurrency'])} "
                     f"| {fmt((best.get('goodput_rps') or 0) / devices, 2)} | {fmt(best.get('usd_per_1k_requests'), 2)} |")

    lines += ["", "## Answer agreement (same questions, first measured answer of each run)", "",
              f"| run vs {base['label']} | questions in both | same answer % | accuracy (this run) | accuracy ({base['label']}) |",
              "|---|---|---|---|---|"]
    for r in runs[1:]:
        common = sorted(set(base["answers"]) & set(r["answers"]))
        if not common:
            lines.append(f"| {r['label']} | 0 | - | - | - |")
            continue
        same = sum(base["answers"][i][0] == r["answers"][i][0] for i in common)
        acc = lambda run: 100 * sum(run["answers"][i][0] == run["answers"][i][1] for i in common) / len(common)  # noqa: E731
        lines.append(f"| {r['label']} | {len(common)} | {100 * same / len(common):.1f} | {acc(r):.1f} | {acc(base):.1f} |")

    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
