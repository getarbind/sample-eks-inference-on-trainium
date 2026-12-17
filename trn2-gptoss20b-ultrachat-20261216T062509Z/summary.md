# UltraChat (first user turn) benchmark: gpt-oss-trn2-tp4-perf

Prompts: UltraChat (first user turn), <= 1024 tokens; max_tokens 512, temperature 0.0, reasoning_effort low; 300 s measured per level after a level warmup (auto), throughput = what finished in that window.
SLA: TTFT <= 1000 ms and TPOT <= 50 ms. In flight = req/s x mean E2E latency (Little's law). Latencies in ms, E2E in s. Cost: $2.23/hr x 1 device(s).

| conc | in flight | ok/fail | in/out tok | req/s | out tok/s | total tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | TPOT p95 | ITL p50 | ITL p99 | E2E p50 | E2E p99 | within SLA % | accuracy % | $/1M out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.0 | 121/0 | 247/433 | 0.40 | 174.7 | 274.0 | 84 | 146 | 152 | 5.53 | 5.55 | 5.56 | 6.07 | 2.91 | 3.01 | 100.0 | - | 3.55 |
| 2 | 2.0 | 194/0 | 220/455 | 0.65 | 294.1 | 436.8 | 98 | 159 | 168 | 6.54 | 6.81 | 6.45 | 8.24 | 3.44 | 3.67 | 100.0 | - | 2.11 |
| 4 | 4.0 | 273/0 | 191/452 | 0.91 | 412.2 | 586.0 | 112 | 166 | 179 | 9.38 | 9.79 | 9.03 | 12.50 | 4.90 | 5.17 | 100.0 | - | 1.50 |
| 8 | 7.9 | 290/0 | 222/428 | 0.97 | 412.1 | 629.2 | 156 | 223 | 383 | 18.74 | 19.50 | 17.63 | 83.19 | 9.67 | 10.27 | 100.0 | - | 1.50 |
| 16 | 16.1 | 489/0 | 223/454 | 1.63 | 741.3 | 1105.0 | 164 | 292 | 654 | 21.38 | 22.35 | 18.99 | 86.75 | 11.01 | 11.78 | 100.0 | - | 0.84 |
| 32 | 31.5 | 745/0 | 231/442 | 2.48 | 1097.6 | 1679.0 | 187 | 606 | 1196 | 28.33 | 29.50 | 23.85 | 152.09 | 14.61 | 15.42 | 98.0 | - | 0.56 |

Server (vLLM /metrics, per request: queue, prefill and decode time; avg/max over the window) and device (Prometheus: DCGM or neuron-monitor on the serving node).

| conc | goodput req/s | req/s/device | $/1k req | $/1M total tok | queue ms | prefill ms | decode ms | running | waiting | KV cache % | preempt | prefix hit % | device util % | device mem GiB | power W | tok/J |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.40 | 0.40 | 1.54 | 2.261 | 0 | 71 | 2401 | 1.0/1.0 | 0.0/0.0 | 0.1/0.3 | 0 | - | 99.5 | 81.0 | - | - |
| 2 | 0.65 | 0.65 | 0.96 | 1.418 | 0 | 75 | 3026 | 2.0/2.0 | 0.0/0.0 | 0.3/0.6 | 0 | - | 99.3 | 81.0 | - | - |
| 4 | 0.91 | 0.91 | 0.68 | 1.057 | 0 | 76 | 4304 | 4.0/4.0 | 0.0/0.0 | 0.5/0.7 | 0 | - | 99.1 | 81.0 | - | - |
| 8 | 0.97 | 0.97 | 0.64 | 0.985 | 3 | 91 | 8059 | 7.9/8.0 | 0.0/0.0 | 1.1/1.4 | 0 | - | 99.0 | 81.2 | - | - |
| 16 | 1.63 | 1.63 | 0.38 | 0.561 | 12 | 93 | 9778 | 16.0/16.0 | 0.0/0.0 | 2.3/2.8 | 0 | - | 98.5 | 81.3 | - | - |
| 32 | 2.43 | 2.48 | 0.25 | 0.369 | 33 | 101 | 12572 | 31.9/32.0 | 0.0/2.0 | 4.6/5.6 | 0 | - | 97.8 | 81.3 | - | - |
