#!/usr/bin/env python3
"""Benchmark a vLLM endpoint with LongBench v2 prompts at several concurrency levels.

LongBench v2 (THUDM, 503 multiple-choice questions over long documents) gives
real long-context prompts instead of the random tokens of the chart's bench mode.
For each concurrency level, N workers send requests back to back (closed loop).
Metrics match the chart's bench summary: TTFT, TPOT, ITL and end-to-end latency
(mean, p50, p90, p95, p99), requests and tokens/s, requests in flight (Little's
law), the share within the latency SLA, and $ per 1M output tokens; plus, for
comparing accelerators: goodput, throughput and $ per device, $ per 1k requests
and per 1M total tokens, the server's queue/prefill/decode time, batch size, KV
cache use, preemptions and prefix cache hits (vLLM /metrics), and the device's
utilization, memory and power (DCGM or neuron-monitor, through Prometheus). The
answers are also scored against the dataset's gold answer.

Two ways to size a level:
  --duration S (default 300): each level runs S seconds of measurement, after a
      level warmup (--level-warmup, default auto: 30 s or about one request cycle)
      whose requests are not in the stats. Workers keep sending until every
      measured request is done, so the load stays at N throughout; throughput is
      what finished inside the window. --ramp-up staggers the workers' start.
  --duration 0: a fixed number of requests (--num-requests, or
      max(--min-requests, 3 x concurrency)), all measured.
Levels take the next prompts in order, so prompts repeat only after the whole
set is used (the chart turns prefix caching off; srv_prefix_cache_hit_pct shows it).

Documents run from 8k to 2M words, far past a serving config's max_model_len, so
each one is cut in the middle (head and tail kept, as LongBench does) to fit
--max-input-tokens, counted with the server's own tokenizer (/tokenize). To
compare two servers, pass the same --max-input-tokens (and --seed) to both.

Everything is saved, per level, and uploaded to --s3-uri after each level:
  config.json             arguments, server /v1/models and /version, cache config,
                          deployment (--deployment-info), dataset and truncation stats
  prompts.jsonl           the prepared prompts (truncated document, question, gold answer)
  warmup.jsonl            the warmup requests (not in the stats)
  c<N>/requests.jsonl     one line per request: phase (warmup/measured/cooldown), the
                          request body, the response (content, reasoning, finish reason,
                          usage), timings, answer, error
  c<N>/server-samples.jsonl  vLLM gauges and counters every --sample-interval seconds
  c<N>/summary.json       the level's metrics
  c<N>/metrics-{before,after}.txt   the server's Prometheus /metrics around the level
  summary.csv, summary.md all levels

Usage (in the cluster, see scripts/longbench-v2-bench.sh; or locally through
`kubectl port-forward svc/$CFG 8080:8080`, with `pip install httpx`):
  scripts/longbench-v2-bench.py --base-url http://localhost:8080 \\
    [--dataset <file|dir|zip|s3://...|https://...>] [--concurrency 1,2,4,8,16,32] \\
    [--duration 300] [--max-tokens 512] [--max-input-tokens auto] \\
    [--device-hourly-usd 2.23 --devices 1] [--prometheus-url http://...:9090] \\
    [--s3-uri s3://<bucket>/benchmarks/longbench-v2/<release>/<ts>/]
Compare runs with scripts/longbench-v2-compare.py.

--dataset takes the Kaggle download (ayeshaimr/longbench-v2: the .zip, the
unzipped folder or its data file, .json/.jsonl/.csv/.parquet), a copy in S3, or
the Hugging Face original (the default). It also takes a chat dataset such as
UltraChat 200k (rows with prompt / messages, e.g. HuggingFaceH4/ultrachat_200k's
test_sft saved as .jsonl): each request is the conversation's first user turn,
sent as is (skipped when over --max-input-tokens), and there is no answer to score.

Requires Python 3.9+, httpx, and the AWS CLI for s3:// paths.
"""
import argparse
import asyncio
import csv
import json
import math
import platform
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from string import Template

import httpx

HF_DATA_URL = "https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/main/data.json"

# LongBench v2's zero-shot prompt (THUDM/LongBench, prompts/0shot.txt).
PROMPT = """Please read the following text and answer the question below.

<text>
{context}
</text>

What is the correct answer to this question: {question}
Choices:
(A) {A}
(B) {B}
(C) {C}
(D) {D}

Format your response as follows: "The correct answer is (insert answer here)"."""

DATA_SUFFIXES = (".json", ".jsonl", ".csv", ".parquet")


def log(msg):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


# ---- Dataset ----------------------------------------------------------------

def fetch_dataset(src, workdir):
    """Return a local data file for a path, folder, zip, s3:// or https:// source."""
    workdir.mkdir(parents=True, exist_ok=True)
    if src.startswith("s3://"):
        if src.endswith("/"):
            dst = workdir / "s3"
            subprocess.run(["aws", "s3", "cp", "--recursive", "--no-progress", src, str(dst)], check=True)
        else:
            dst = workdir / src.rsplit("/", 1)[-1]
            subprocess.run(["aws", "s3", "cp", "--no-progress", src, str(dst)], check=True)
        return fetch_dataset(str(dst), workdir)
    if src.startswith(("http://", "https://")):
        dst = workdir / (src.rsplit("/", 1)[-1].split("?")[0] or "data.json")
        log(f"Downloading {src}")
        with urllib.request.urlopen(src) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)
        return fetch_dataset(str(dst), workdir)
    path = Path(src)
    if path.suffix == ".zip":
        dst = workdir / path.stem
        with zipfile.ZipFile(path) as z:
            z.extractall(dst)
        path = dst
    if path.is_dir():
        files = sorted((p for p in path.rglob("*") if p.suffix in DATA_SUFFIXES), key=lambda p: -p.stat().st_size)
        if not files:
            sys.exit(f"No {'/'.join(DATA_SUFFIXES)} file in {path}")
        path = files[0]  # the largest: the one with the documents
    if not path.is_file():
        sys.exit(f"Dataset not found: {src}")
    return path


def load_rows(path):
    log(f"Loading {path} ({path.stat().st_size / 1e6:.0f} MB)")
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        return data["data"] if isinstance(data, dict) and "data" in data else data
    if path.suffix == ".jsonl":
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.suffix == ".csv":
        csv.field_size_limit(sys.maxsize)
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    if path.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    sys.exit(f"Unsupported dataset file: {path}")


def normalize_chat(row, i):
    """One chat row (UltraChat 200k: prompt, prompt_id, messages) -> its first user turn."""
    messages = row.get("messages")
    first_user = next((m.get("content") for m in (list(messages) if messages is not None else [])
                       if isinstance(m, dict) and m.get("role") == "user"), None)
    text = row.get("prompt") or first_user
    if not text:
        return None
    return {"id": str(row.get("prompt_id") or row.get("id") or i), "kind": "chat", "domain": None,
            "sub_domain": None, "difficulty": None, "length": None, "answer": None, "prompt": text}


def normalize(row, i):
    """One LongBench v2 row -> the fields used here, whatever the column spelling."""
    if row.get("messages") is not None or ("prompt" in row and "question" not in row):
        return normalize_chat(row, i)

    def get(*keys):
        for k in keys:
            if row.get(k) not in (None, ""):
                return row[k]
        return None

    choices = [get(f"choice_{c}", f"choice{c}", f"option_{c}", c) for c in "ABCD"]
    if None in choices and isinstance(row.get("choices"), (list, tuple)) and len(row["choices"]) == 4:
        choices = list(row["choices"])
    item = {
        "id": str(get("_id", "id") or i),
        "domain": get("domain"),
        "sub_domain": get("sub_domain"),
        "difficulty": get("difficulty"),
        "length": get("length"),
        "question": get("question"),
        "choices": choices,
        "answer": (str(get("answer") or "").strip().upper()[:1] or None),
        "context": get("context", "document", "text"),
    }
    if item["question"] is None or item["context"] is None or None in choices:
        sys.exit(f"Row {i} lacks context/question/choice_A-D. Columns: {sorted(row)}")
    return item


def build_prompt(item, context):
    a, b, c, d = item["choices"]
    return PROMPT.format(context=context, question=item["question"].strip(), A=a, B=b, C=c, D=d)


# ---- Server -----------------------------------------------------------------

async def tokenize_chat(client, args, content):
    r = await client.post(f"{args.base_url}/tokenize", json={
        "model": args.model, "messages": [{"role": "user", "content": content}], "add_generation_prompt": True})
    r.raise_for_status()
    return r.json()


async def tokenize_text(client, args, text):
    r = await client.post(f"{args.base_url}/tokenize", json={"model": args.model, "prompt": text, "add_special_tokens": False})
    r.raise_for_status()
    return r.json()["tokens"]


async def detokenize(client, args, tokens):
    r = await client.post(f"{args.base_url}/detokenize", json={"model": args.model, "tokens": tokens})
    r.raise_for_status()
    return r.json()["prompt"]


async def prepare(client, args, item, max_input):
    """Cut the document in the middle so the whole chat prompt fits max_input tokens."""
    if item.get("kind") == "chat":  # sent as is: skipped when too long
        count = (await tokenize_chat(client, args, item["prompt"]))["count"]
        if count > max_input:
            raise ValueError(f"prompt has {count} tokens")
        return {"id": item["id"], "domain": None, "sub_domain": None, "difficulty": None, "length": None,
                "answer": None, "context_chars": len(item["prompt"]), "context_chars_kept": len(item["prompt"]),
                "truncated": False, "prompt_tokens": count, "prompt": item["prompt"]}
    overhead = (await tokenize_chat(client, args, build_prompt(item, "")))["count"]
    budget = max_input - overhead
    if budget < 256:
        raise ValueError(f"question and choices alone take {overhead} tokens")
    context = item["context"]
    # Pre-cut by characters (well over 1 char/token) so huge documents don't
    # round-trip through /tokenize whole.
    if len(context) > budget * 16:
        context = context[: budget * 8] + context[-budget * 8:]
    tokens = await tokenize_text(client, args, context)
    truncated = len(context) < len(item["context"]) or len(tokens) > budget
    while True:
        if len(tokens) > budget:
            head = budget // 2
            context = await detokenize(client, args, tokens[:head]) + await detokenize(client, args, tokens[len(tokens) - (budget - head):])
        prompt = build_prompt(item, context)
        count = (await tokenize_chat(client, args, prompt))["count"]
        if count <= max_input:
            break
        budget -= max(32, count - max_input)  # re-tokenizing at the cut can merge differently
    return {
        "id": item["id"], "domain": item["domain"], "sub_domain": item["sub_domain"],
        "difficulty": item["difficulty"], "length": item["length"], "answer": item["answer"],
        "context_chars": len(item["context"]), "context_chars_kept": len(context),
        "truncated": truncated, "prompt_tokens": count, "prompt": prompt,
    }


async def get_text(client, url):
    try:
        r = await client.get(url, timeout=30)
        return r.text if r.status_code == 200 else f"HTTP {r.status_code}"
    except httpx.HTTPError as e:
        return f"error: {e!r}"


# ---- Server and hardware metrics ----------------------------------------------

PROM_LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)")

# Per sample, the first of these vLLM series the server exposes (names vary by
# version), summed over label sets.
SERVER_SERIES = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "kv_cache": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),  # 0-1
    "queue_s": ("vllm:request_queue_time_seconds_sum",),
    "queue_n": ("vllm:request_queue_time_seconds_count",),
    "prefill_s": ("vllm:request_prefill_time_seconds_sum",),
    "prefill_n": ("vllm:request_prefill_time_seconds_count",),
    "decode_s": ("vllm:request_decode_time_seconds_sum",),
    "decode_n": ("vllm:request_decode_time_seconds_count",),
    "preemptions": ("vllm:num_preemptions_total", "vllm:num_preemptions"),
    "prefix_hits": ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"),
    "prefix_queries": ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"),
    "prompt_tokens": ("vllm:prompt_tokens_total",),
    "generation_tokens": ("vllm:generation_tokens_total",),
}

# Device metrics through Prometheus, averaged over the measurement window on the
# serving pod's node ($node, $iid = its EC2 instance id) and on the devices busy
# in it (other devices of the node idle or serve something else).
GPU_ACTIVE = 'on (gpu) (avg_over_time(DCGM_FI_DEV_GPU_UTIL{hostname="$node"}[$w]) > 1)'
NEURON_DEVICE_UTIL = ('avg by (neuron_device) (sum by (neuron_device, neuroncore) '
                      '(avg_over_time(neuroncore_utilization_ratio{instance_id="$iid"}[$w])))')
HW_QUERIES = {
    "gpu": {
        "hw_util_pct": 'avg(avg_over_time(DCGM_FI_DEV_GPU_UTIL{hostname="$node"}[$w]) > 1)',
        "hw_tensor_active_pct": f'100 * avg(avg_over_time(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{{hostname="$node"}}[$w]) and {GPU_ACTIVE})',
        "hw_mem_used_gib": f'sum(avg_over_time(DCGM_FI_DEV_FB_USED{{hostname="$node"}}[$w]) and {GPU_ACTIVE}) / 1024',
        "hw_power_w": f'sum(avg_over_time(DCGM_FI_DEV_POWER_USAGE{{hostname="$node"}}[$w]) and {GPU_ACTIVE})',
    },
    "neuron": {
        "hw_util_pct": f"100 * avg(({NEURON_DEVICE_UTIL}) > 0.01)",
        # All Neuron runtimes of the node: just this endpoint's when it is alone there.
        "hw_mem_used_gib": 'sum(avg_over_time(neuron_runtime_memory_used_bytes{instance_id="$iid", memory_location!="host"}[$w])) / 2^30',
    },
}
HW_KEYS = ("hw_util_pct", "hw_tensor_active_pct", "hw_mem_used_gib", "hw_power_w")


def parse_metrics(text):
    """Prometheus text -> {name: value summed over label sets}, without histogram buckets."""
    out = {}
    for line in text.splitlines():
        m = PROM_LINE.match(line)
        if not m or m.group(1).endswith(("_bucket", "_created")):
            continue
        try:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
        except ValueError:
            pass
    return out


def metric_labels(text, name):
    """The labels of a series' first line, e.g. vllm:cache_config_info's settings."""
    for line in text.splitlines():
        if line.startswith(name + "{"):
            return dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', line))
    return None


async def server_sample(client, args, t0):
    metrics = parse_metrics(await get_text(client, f"{args.base_url}/metrics"))
    sample = {"t": time.perf_counter() - t0}
    for key, names in SERVER_SERIES.items():
        sample[key] = next((metrics[n] for n in names if n in metrics), None)
    return sample


def server_stats(samples, ws, we):
    """Counter deltas and gauge averages of the vLLM samples inside the window."""
    inside = [s for s in samples if ws <= s["t"] <= we] or samples
    stats = dict.fromkeys(("srv_mean_queue_ms", "srv_mean_prefill_ms", "srv_mean_decode_ms", "srv_preemptions",
                           "srv_prefix_cache_hit_pct", "srv_mean_running", "srv_max_running", "srv_mean_waiting",
                           "srv_max_waiting", "srv_mean_kv_cache_pct", "srv_max_kv_cache_pct"))
    if not inside:
        return stats
    first, last = inside[0], inside[-1]

    def delta(k):
        return last[k] - first[k] if first[k] is not None and last[k] is not None else None

    def per_request_ms(k):
        total, n = delta(f"{k}_s"), delta(f"{k}_n")
        return 1000 * total / n if total is not None and n else None

    def gauge(k, f, scale=1):
        values = [s[k] for s in inside if s[k] is not None]
        return scale * f(values) if values else None

    hits, queries = delta("prefix_hits"), delta("prefix_queries")
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    stats.update({
        "srv_mean_queue_ms": per_request_ms("queue"),
        "srv_mean_prefill_ms": per_request_ms("prefill"),
        "srv_mean_decode_ms": per_request_ms("decode"),
        "srv_preemptions": delta("preemptions"),
        "srv_prefix_cache_hit_pct": 100 * hits / queries if hits is not None and queries else None,
        "srv_mean_running": gauge("running", mean), "srv_max_running": gauge("running", max),
        "srv_mean_waiting": gauge("waiting", mean), "srv_max_waiting": gauge("waiting", max),
        "srv_mean_kv_cache_pct": gauge("kv_cache", mean, 100), "srv_max_kv_cache_pct": gauge("kv_cache", max, 100),
    })
    return stats


async def prom_query(client, args, query, at):
    try:
        r = await client.get(f"{args.prometheus_url}/api/v1/query", params={"query": query, "time": at}, timeout=30)
        result = r.json()["data"]["result"]
        value = float(result[0]["value"][1]) if result else None
        return None if value is None or math.isnan(value) else value
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
        log(f"  Prometheus query failed ({e!r}): {query}")
        return None


async def hardware_stats(client, args, end_wall, seconds):
    stats = dict.fromkeys(HW_KEYS)
    node = (args.deployment.get("node") or {})
    if not args.prometheus_url or not node.get("name"):
        return stats
    subs = {"node": node["name"], "iid": (node.get("provider_id") or "").rsplit("/", 1)[-1],
            "w": f"{max(10, round(seconds))}s"}
    hardware = (args.deployment.get("values") or {}).get("hardware")
    for hw in [hardware] if hardware in HW_QUERIES else HW_QUERIES:
        for key, query in HW_QUERIES[hw].items():
            if stats[key] is None:
                stats[key] = await prom_query(client, args, Template(query).substitute(subs), end_wall)
    return stats


# ---- Requests ---------------------------------------------------------------

ANSWER_RE = (re.compile(r"The correct answer is \(([A-D])\)"), re.compile(r"The correct answer is:?\s*\(?([A-D])\b"))


def extract_answer(text):
    text = text.replace("*", "")
    for pattern in ANSWER_RE:
        m = pattern.findall(text)
        if m:
            return m[-1]
    return None


async def send(client, args, p):
    """One streamed chat request; returns its full record (request, response, timings)."""
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": p["prompt"]}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    if args.ignore_eos:
        body["ignore_eos"] = True
    rec = {"id": p["id"], "domain": p["domain"], "difficulty": p["difficulty"], "length": p["length"],
           "gold": p["answer"], "request": body, "start_time": datetime.now(timezone.utc).isoformat()}
    content, reasoning, itl = [], [], []
    ttft = last = finish = usage = None
    status = None
    t0 = time.perf_counter()
    try:
        async with client.stream("POST", f"{args.base_url}/v1/chat/completions", json=body) as r:
            status = r.status_code
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {(await r.aread()).decode(errors='replace')[:4000]}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    c = delta.get("content") or ""
                    rs = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if c or rs:
                        now = time.perf_counter()
                        if ttft is None:
                            ttft = now - t0
                        else:
                            itl.append(now - last)
                        last = now
                        content.append(c)
                        reasoning.append(rs)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        error = None if ttft is not None else "no tokens in the response"
    except Exception as e:  # noqa: BLE001 - every failure is recorded, not raised
        error = f"{type(e).__name__}: {e}"
    e2e = time.perf_counter() - t0
    text = "".join(content)
    out_tokens = (usage or {}).get("completion_tokens") or len(itl) + (ttft is not None)
    pred = extract_answer(text) or extract_answer("".join(reasoning))
    rec.update({
        "end_time": datetime.now(timezone.utc).isoformat(),
        "http_status": status,
        "error": error,
        "response": {"content": text, "reasoning": "".join(reasoning), "finish_reason": finish, "usage": usage},
        "prompt_tokens": (usage or {}).get("prompt_tokens") or p["prompt_tokens"],
        "output_tokens": out_tokens,
        "ttft_ms": None if ttft is None else ttft * 1000,
        "tpot_ms": (e2e - ttft) * 1000 / (out_tokens - 1) if ttft is not None and out_tokens > 1 else None,
        "e2el_ms": e2e * 1000,
        "itl_ms": [x * 1000 for x in itl],
        "predicted": pred,
        "correct": None if not p["answer"] else pred == p["answer"],
    })
    return rec


def client_for(args, concurrency):
    return httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout, connect=30),
        limits=httpx.Limits(max_connections=concurrency + 2, max_keepalive_connections=concurrency + 2),
    )


def level_warmup_s(args, concurrency, prev):
    """Seconds of a timed level before measuring: steady state needs about one request cycle."""
    if not args.duration:
        return 0.0
    if args.level_warmup != "auto":
        return float(args.level_warmup)
    # A closed loop's latency grows about linearly with concurrency once saturated.
    guess = prev["mean_e2el_ms"] / 1000 * concurrency / prev["concurrency"] if prev and prev["mean_e2el_ms"] else 0
    return min(300.0, max(30.0, guess))


async def run_level(args, concurrency, prompts, cursor, n_requests, warmup_s, level_dir):
    """One level; returns its summary and the next prompt's index."""
    level_dir.mkdir(parents=True, exist_ok=True)
    timed = args.duration > 0
    ws, we = (warmup_s, warmup_s + args.duration) if timed else (0.0, math.inf)
    state = {"cursor": cursor, "sent": 0, "measuring": 0}
    records, samples = [], []
    stop = asyncio.Event()
    async with client_for(args, concurrency) as client:
        (level_dir / "metrics-before.txt").write_text(await get_text(client, f"{args.base_url}/metrics"))
        t0, wall0 = time.perf_counter(), time.time()
        with open(level_dir / "requests.jsonl", "w") as f:
            async def worker(i):
                await asyncio.sleep(args.ramp_up * i / concurrency)
                while not stop.is_set():
                    start = time.perf_counter() - t0
                    if timed:
                        phase = "warmup" if start < ws else "measured" if start < we else "cooldown"
                        if phase == "cooldown" and not state["measuring"]:
                            break
                    elif state["sent"] >= n_requests:
                        break
                    else:
                        phase = "measured"
                    p = prompts[state["cursor"] % len(prompts)]
                    state["cursor"] += 1
                    state["sent"] += 1
                    state["measuring"] += phase == "measured"
                    rec = await send(client, args, p)
                    state["measuring"] -= phase == "measured"
                    rec.update(concurrency=concurrency, phase=phase, t_start_s=start, t_end_s=time.perf_counter() - t0)
                    records.append(rec)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    status = rec["error"] or (f"TTFT {rec['ttft_ms']:.0f} ms, {rec['output_tokens']} tok, "
                                              f"E2E {rec['e2el_ms'] / 1000:.1f} s"
                                              + (f", answer {rec['predicted']}/{rec['gold']}" if rec["gold"] else ""))
                    progress = f"{rec['t_end_s']:.0f}/{we:.0f} s" if timed else f"{len(records)}/{n_requests}"
                    log(f"  c={concurrency} [{progress}] {phase} {rec['id']}: {status}")
                    if timed and rec["t_end_s"] >= we and not state["measuring"]:
                        break
                if timed:
                    stop.set()  # the window is over and its requests are done: cancel the cooldown ones

            async def sampler():
                while True:
                    samples.append(await server_sample(client, args, t0))
                    await asyncio.sleep(args.sample_interval)

            sampling = asyncio.create_task(sampler())
            workers = [asyncio.create_task(worker(i)) for i in range(concurrency)]
            if timed:
                await stop.wait()
                for w in workers:
                    w.cancel()
            for result in await asyncio.gather(*workers, return_exceptions=True):
                if isinstance(result, Exception):
                    raise result
            end = time.perf_counter() - t0
            sampling.cancel()
        samples.append(await server_sample(client, args, t0))
        (level_dir / "metrics-after.txt").write_text(await get_text(client, f"{args.base_url}/metrics"))
        with open(level_dir / "server-samples.jsonl", "w") as f:
            f.writelines(json.dumps(s) + "\n" for s in samples)
        server = server_stats(samples, ws, we)  # count mode: up to the final sample, just after the end
        we = min(we, end)
        hw = await hardware_stats(client, args, wall0 + we, we - ws)
    summary = summarize(args, concurrency, records, (ws, we), server, hw)
    (level_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary, state["cursor"]


# ---- Metrics ----------------------------------------------------------------

def percentile(values, q):
    """Linear interpolation between closest ranks (numpy's default)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(args, concurrency, records, window, server, hw):
    """Latency and quality over the measured requests; throughput over what finished in the window."""
    ws, we = window
    measured = [r for r in records if r["phase"] == "measured"]
    ok = [r for r in measured if not r["error"]]
    finished = [r for r in records if not r["error"] and ws <= r["t_end_s"] <= we]
    duration = we - ws
    out_tokens = sum(r["output_tokens"] for r in finished)
    in_tokens = sum(r["prompt_tokens"] for r in finished)
    s = {
        "concurrency": concurrency,
        "requests": len(measured),
        "completed": len(ok),
        "failed": len(measured) - len(ok),
        "duration_s": duration,
        "request_throughput": len(finished) / duration,
        "output_throughput": out_tokens / duration,
        "total_token_throughput": (in_tokens + out_tokens) / duration,
        "mean_input_tokens": sum(r["prompt_tokens"] for r in ok) / len(ok) if ok else None,
        "mean_output_tokens": sum(r["output_tokens"] for r in ok) / len(ok) if ok else None,
    }
    series = {
        "ttft": [r["ttft_ms"] for r in ok],
        "tpot": [r["tpot_ms"] for r in ok if r["tpot_ms"] is not None],
        "itl": [x for r in ok for x in r["itl_ms"]],
        "e2el": [r["e2el_ms"] for r in ok],
    }
    for m, values in series.items():
        s[f"mean_{m}_ms"] = sum(values) / len(values) if values else None
        for q, name in ((50, "median"), (90, "p90"), (95, "p95"), (99, "p99")):
            s[f"{name}_{m}_ms"] = percentile(values, q)
    # Little's law: the concurrency the server actually sustained.
    s["in_flight"] = s["request_throughput"] * s["mean_e2el_ms"] / 1000 if ok else None
    within = [r for r in ok if (r["ttft_ms"] <= args.slo_ttft_ms)
              and (r["tpot_ms"] is None or r["tpot_ms"] <= args.slo_tpot_ms)]
    s["within_slo_pct"] = 100 * len(within) / len(measured) if measured else None
    graded = [r for r in ok if r["correct"] is not None]
    s["answered_pct"] = 100 * sum(r["predicted"] is not None for r in graded) / len(graded) if graded else None
    s["accuracy_pct"] = 100 * sum(r["correct"] for r in graded) / len(graded) if graded else None
    hourly = args.device_hourly_usd * args.devices

    def usd_per(rate, unit):  # $ per `unit` of something done at `rate` per second
        return hourly / (rate * 3600) * unit if hourly and rate else None

    s["usd_per_1m_output"] = usd_per(s["output_throughput"], 1e6)
    # For comparing accelerators: requests within the SLA per second, per-device
    # rates, and cost per request and per token of prompt + output.
    s["level_warmup_s"] = ws
    s["goodput_rps"] = s["request_throughput"] * s["within_slo_pct"] / 100 if s["within_slo_pct"] is not None else None
    s["request_throughput_per_device"] = s["request_throughput"] / args.devices
    s["total_token_throughput_per_device"] = s["total_token_throughput"] / args.devices
    s["usd_per_1k_requests"] = usd_per(s["request_throughput"], 1e3)
    s["usd_per_1m_total_tokens"] = usd_per(s["total_token_throughput"], 1e6)
    s.update(server)
    s.update(hw)
    s["total_tokens_per_joule"] = s["total_token_throughput"] / hw["hw_power_w"] if hw["hw_power_w"] else None
    return s


def fmt(v, d=1):
    return "-" if v is None else f"{v:.{d}f}"


def pair(a, b, d=1):
    return "-" if a is None and b is None else f"{fmt(a, d)}/{fmt(b, d)}"


def write_summary(args, summaries, out):
    if not summaries:
        return
    keys = list(summaries[0])
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summaries)
    sizing = (f"{args.duration:g} s measured per level after a level warmup ({args.level_warmup}), "
              "throughput = what finished in that window" if args.duration else "a fixed number of requests per level")
    lines = [
        f"# {args.dataset_name} benchmark: {args.label or args.base_url}",
        "",
        f"Prompts: {args.dataset_name}, <= {args.max_input_tokens} tokens; max_tokens {args.max_tokens}, "
        f"temperature {args.temperature}, reasoning_effort {args.reasoning_effort or 'server default'}; {sizing}.",
        f"SLA: TTFT <= {args.slo_ttft_ms:g} ms and TPOT <= {args.slo_tpot_ms:g} ms. "
        "In flight = req/s x mean E2E latency (Little's law). Latencies in ms, E2E in s. "
        f"Cost: ${args.device_hourly_usd:g}/hr x {args.devices} device(s).",
        "",
        "| conc | in flight | ok/fail | in/out tok | req/s | out tok/s | total tok/s | TTFT p50 | TTFT p95 | TTFT p99 "
        "| TPOT p50 | TPOT p95 | ITL p50 | ITL p99 | E2E p50 | E2E p99 | within SLA % | accuracy % | $/1M out |",
        "|" + "---|" * 19,
    ]
    for s in summaries:
        lines.append(
            f"| {s['concurrency']} | {fmt(s['in_flight'])} | {s['completed']}/{s['failed']} "
            f"| {fmt(s['mean_input_tokens'], 0)}/{fmt(s['mean_output_tokens'], 0)} | {fmt(s['request_throughput'], 2)} "
            f"| {fmt(s['output_throughput'])} | {fmt(s['total_token_throughput'])} "
            f"| {fmt(s['median_ttft_ms'], 0)} | {fmt(s['p95_ttft_ms'], 0)} | {fmt(s['p99_ttft_ms'], 0)} "
            f"| {fmt(s['median_tpot_ms'], 2)} | {fmt(s['p95_tpot_ms'], 2)} | {fmt(s['median_itl_ms'], 2)} | {fmt(s['p99_itl_ms'], 2)} "
            f"| {fmt(s['median_e2el_ms'] and s['median_e2el_ms'] / 1000, 2)} | {fmt(s['p99_e2el_ms'] and s['p99_e2el_ms'] / 1000, 2)} "
            f"| {fmt(s['within_slo_pct'])} | {fmt(s['accuracy_pct'])} | {fmt(s['usd_per_1m_output'], 2)} |")
    lines += [
        "",
        "Server (vLLM /metrics, per request: queue, prefill and decode time; avg/max over the window) and "
        "device (Prometheus: DCGM or neuron-monitor on the serving node).",
        "",
        "| conc | goodput req/s | req/s/device | $/1k req | $/1M total tok | queue ms | prefill ms | decode ms "
        "| running | waiting | KV cache % | preempt | prefix hit % | device util % | device mem GiB | power W | tok/J |",
        "|" + "---|" * 17,
    ]
    for s in summaries:
        lines.append(
            f"| {s['concurrency']} | {fmt(s['goodput_rps'], 2)} | {fmt(s['request_throughput_per_device'], 2)} "
            f"| {fmt(s['usd_per_1k_requests'], 2)} | {fmt(s['usd_per_1m_total_tokens'], 3)} "
            f"| {fmt(s['srv_mean_queue_ms'], 0)} | {fmt(s['srv_mean_prefill_ms'], 0)} | {fmt(s['srv_mean_decode_ms'], 0)} "
            f"| {pair(s['srv_mean_running'], s['srv_max_running'])} | {pair(s['srv_mean_waiting'], s['srv_max_waiting'])} "
            f"| {pair(s['srv_mean_kv_cache_pct'], s['srv_max_kv_cache_pct'])} | {fmt(s['srv_preemptions'], 0)} "
            f"| {fmt(s['srv_prefix_cache_hit_pct'])} | {fmt(s['hw_util_pct'])} | {fmt(s['hw_mem_used_gib'])} "
            f"| {fmt(s['hw_power_w'], 0)} | {fmt(s['total_tokens_per_joule'], 2)} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def s3_sync(args, out):
    if not args.s3_uri:
        return
    r = subprocess.run(["aws", "s3", "sync", "--no-progress", "--only-show-errors", str(out), args.s3_uri])
    if r.returncode:
        log(f"WARNING: upload to {args.s3_uri} failed ({r.returncode}); results are still in {out}")


# ---- Main -------------------------------------------------------------------

def load_deployment(args):
    """The serving deployment (helm values, pod, node) as written by longbench-v2-bench.sh."""
    path = Path(args.deployment_info) if args.deployment_info else None
    args.deployment = json.loads(path.read_text()) if path and path.is_file() else {}
    values = args.deployment.get("values") or {}
    if not args.device_hourly_usd:
        args.device_hourly_usd = float((values.get("bench") or {}).get("deviceHourlyUsd") or 0)
    if not args.devices:
        args.devices = int((values.get("resources") or {}).get("devices") or 1)
    node = args.deployment.get("node") or {}
    if args.deployment:
        log(f"Deployment: {values.get('hardware')} on {node.get('instance_type')} ({node.get('name')}), "
            f"{args.devices} device(s), ${args.device_hourly_usd:g}/device-hr")


async def main(args):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) / run_id
    out.mkdir(parents=True, exist_ok=True)
    if args.s3_uri:
        args.s3_uri = args.s3_uri.rstrip("/") + "/"
    log(f"Results: {out}" + (f" -> {args.s3_uri}" if args.s3_uri else ""))
    load_deployment(args)

    async with client_for(args, 16) as client:
        models = (await client.get(f"{args.base_url}/v1/models")).json()
        if not args.model:
            args.model = models["data"][0]["id"]
        version = await get_text(client, f"{args.base_url}/version")
        metrics_text = await get_text(client, f"{args.base_url}/metrics")
        max_model_len = (await tokenize_chat(client, args, "x")).get("max_model_len") or models["data"][0].get("max_model_len")
        if args.max_input_tokens == "auto":
            # Room for the output, and a margin for the template's end tokens.
            args.max_input_tokens = max_model_len - args.max_tokens - 64
        args.max_input_tokens = int(args.max_input_tokens)
        log(f"Model {args.model}, max_model_len {max_model_len}: prompts <= {args.max_input_tokens} tokens, "
            f"max_tokens {args.max_tokens}")

        rows = load_rows(fetch_dataset(args.dataset, Path(args.out) / "dataset"))
        items = [it for it in (normalize(r, i) for i, r in enumerate(rows)) if it]
        del rows
        args.dataset_name = "UltraChat (first user turn)" if items and items[0].get("kind") == "chat" else "LongBench v2"
        log(f"{len(items)} {args.dataset_name} items")
        random.Random(args.seed).shuffle(items)
        levels = [int(c) for c in args.concurrency.split(",")]
        if args.duration:
            per_level = {}
            needed = args.max_prompts or len(items)  # timed levels use as many as they get through
        else:
            per_level = {c: args.num_requests or max(args.min_requests, 3 * c) for c in levels}
            needed = sum(per_level.values()) + args.warmup

        log(f"Preparing up to {needed} prompts (counted with the server's tokenizer)")
        sem = asyncio.Semaphore(16)

        async def prep(item):
            async with sem:
                try:
                    return await prepare(client, args, item, args.max_input_tokens)
                except (ValueError, httpx.HTTPError) as e:
                    log(f"  skipped {item['id']}: {e}")
                    return None

        prompts = []
        for item_batch in (items[i:i + 64] for i in range(0, len(items), 64)):
            prompts += [p for p in await asyncio.gather(*(prep(it) for it in item_batch)) if p]
            log(f"  {min(len(prompts), needed)}/{needed} prepared")
            if len(prompts) >= needed:
                break
        prompts = prompts[:needed]
        del items
    if len(prompts) <= args.warmup:
        sys.exit(f"Only {len(prompts)} prompts prepared; see the skipped items above")
    with open(out / "prompts.jsonl", "w") as f:
        for p in prompts:
            f.write(json.dumps(p) + "\n")
    warmup, prompts = prompts[:args.warmup], prompts[args.warmup:]

    config = {
        "run_id": run_id, "label": args.label,
        "args": {k: v for k, v in vars(args).items() if k != "deployment"},
        "client": {"host": socket.gethostname(), "python": platform.python_version(), "httpx": httpx.__version__},
        "max_model_len": max_model_len, "server_models": models, "server_version": version,
        "server_cache_config": metric_labels(metrics_text, "vllm:cache_config_info"),
        "deployment": args.deployment,
        "levels": per_level or {c: f"{args.duration:g} s" for c in levels}, "prompts": len(prompts),
        "prompt_tokens": {"mean": sum(p["prompt_tokens"] for p in prompts) / len(prompts),
                          "min": min(p["prompt_tokens"] for p in prompts),
                          "max": max(p["prompt_tokens"] for p in prompts)},
        "truncated": sum(p["truncated"] for p in prompts),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log(f"Prompts: {config['prompt_tokens']} tokens, {config['truncated']}/{len(prompts)} truncated")
    if args.duration:
        log(f"Each level: {args.duration:g} s measured + level warmup ({args.level_warmup}) + drain; "
            f"at least {len(levels) * (args.duration + 30) / 60:.0f} min for {len(levels)} levels")

    # Warmup (not in the stats): the first long request can hit a graph that
    # isn't compiled yet; it compiles then, minutes on Trainium.
    if warmup:
        log(f"Warmup: {len(warmup)} request(s)")
        async with client_for(args, 1) as client:
            with open(out / "warmup.jsonl", "w") as f:
                for p in warmup:
                    rec = await send(client, args, p)
                    f.write(json.dumps(rec) + "\n")
                    log(f"  warmup {rec['id']}: " + (rec["error"] or f"TTFT {rec['ttft_ms']:.0f} ms, E2E {rec['e2el_ms'] / 1000:.1f} s"))
                    if rec["ttft_ms"] and rec["ttft_ms"] > 60_000:
                        log("  WARNING: TTFT over 60 s: likely a graph compiled at request time (cache miss)")
    s3_sync(args, out)

    summaries = []
    cursor, wrapped = 0, False
    for c in levels:
        warm = level_warmup_s(args, c, summaries[-1] if summaries else None)
        log(f"Concurrency {c}: " + (f"{warm:.0f} s level warmup, then {args.duration:g} s measured" if args.duration
                                    else f"{per_level[c]} requests"))
        s, cursor = await run_level(args, c, prompts, cursor, per_level.get(c), warm, out / f"c{c}")
        summaries.append(s)
        log(f"  c={c}: {s['completed']} ok / {s['failed']} failed, {fmt(s['request_throughput'], 2)} req/s, "
            f"{fmt(s['output_throughput'])} out tok/s, TTFT p50 {fmt(s['median_ttft_ms'], 0)} ms, "
            f"TPOT p50 {fmt(s['median_tpot_ms'], 2)} ms, running {fmt(s['srv_mean_running'])}, "
            f"KV {fmt(s['srv_mean_kv_cache_pct'])}%, util {fmt(s['hw_util_pct'])}%, accuracy {fmt(s['accuracy_pct'])}%")
        if cursor > len(prompts) and not wrapped:
            wrapped = True
            log(f"  all {len(prompts)} prompts used: later requests repeat them")
        write_summary(args, summaries, out)
        s3_sync(args, out)
    print("\n" + (out / "summary.md").read_text(), flush=True)
    if args.s3_uri:
        log(f"==> {args.s3_uri}")
    return 0 if all(s["failed"] == 0 for s in summaries) else 1


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base-url", default="http://localhost:8080", help="the vLLM server, without /v1")
    p.add_argument("--model", default="", help="model id (default: the server's first)")
    p.add_argument("--label", default="", help="name of this run in the summary and the comparison, e.g. the release")
    p.add_argument("--dataset", default=HF_DATA_URL, help="file, folder, .zip, s3:// or https:// (default: Hugging Face)")
    p.add_argument("--concurrency", default="1,2,4,8,16,32", help="comma-separated levels")
    p.add_argument("--duration", type=float, default=300, help="seconds measured per level (0: count requests instead)")
    p.add_argument("--level-warmup", default="auto",
                   help="seconds of each timed level before measuring (auto: 30, or about one request cycle)")
    p.add_argument("--ramp-up", type=float, default=0, help="seconds over which a level's workers start")
    p.add_argument("--max-prompts", type=int, default=0, help="timed levels: prompts to prepare (default: all)")
    p.add_argument("--num-requests", type=int, default=0,
                   help="--duration 0: requests per level (default: max(--min-requests, 3 x concurrency))")
    p.add_argument("--min-requests", type=int, default=16)
    p.add_argument("--warmup", type=int, default=2, help="requests before the first level, not in the stats")
    p.add_argument("--max-tokens", type=int, default=512, help="max output tokens per request")
    p.add_argument("--max-input-tokens", default="auto", help="prompt token cap (default: max_model_len - max_tokens - 64)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high", ""],
                   help="gpt-oss reasoning effort ('' = server default); low leaves room for the answer")
    p.add_argument("--ignore-eos", action="store_true", help="always generate max_tokens (fixed output length)")
    p.add_argument("--slo-ttft-ms", type=float, default=1000, help="as the chart's bench.slo")
    p.add_argument("--slo-tpot-ms", type=float, default=50)
    p.add_argument("--device-hourly-usd", type=float, default=0,
                   help="$/hr of one device (Trainium2 device or GPU; default: the deployment's bench.deviceHourlyUsd)")
    p.add_argument("--devices", type=int, default=0, help="devices behind the endpoint (default: the deployment's, else 1)")
    p.add_argument("--deployment-info", default="", help="JSON of the serving deployment, from longbench-v2-bench.sh")
    p.add_argument("--prometheus-url", default="", help="Prometheus with DCGM / neuron-monitor metrics, for device stats")
    p.add_argument("--sample-interval", type=float, default=2, help="seconds between vLLM /metrics samples")
    p.add_argument("--timeout", type=float, default=1800, help="per-request timeout, s")
    p.add_argument("--seed", type=int, default=0, help="prompt order")
    p.add_argument("--out", default="results/longbench-v2", help="local results folder")
    p.add_argument("--s3-uri", default="", help="upload results here after each level")
    args = p.parse_args()
    args.base_url = args.base_url.rstrip("/")
    args.prometheus_url = args.prometheus_url.rstrip("/")
    return args


if __name__ == "__main__":
    sys.exit(asyncio.run(main(parse_args())))
