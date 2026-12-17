# LongBench v2 benchmark: gpt-oss-trn2-tp4-perf

Prompts: LongBench v2, cut to <= 7616 tokens; max_tokens 1024, temperature 0.0, reasoning_effort low; 300 s measured per level after a level warmup (auto), throughput = what finished in that window.
SLA: TTFT <= 3000 ms and TPOT <= 50 ms. In flight = req/s x mean E2E latency (Little's law). Latencies in ms, E2E in s. Cost: $2.23/hr x 1 device(s).

| conc | in flight | ok/fail | in/out tok | req/s | out tok/s | total tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | TPOT p95 | ITL p50 | ITL p99 | E2E p50 | E2E p99 | within SLA % | accuracy % | $/1M out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.0 | 144/0 | 7604/181 | 0.48 | 86.5 | 3736.2 | 1090 | 1138 | 1144 | 5.50 | 5.61 | 5.64 | 6.76 | 1.74 | 4.46 | 100.0 | 32.6 | 7.16 |
| 2 | 2.0 | 186/0 | 7606/157 | 0.62 | 98.4 | 4814.5 | 1105 | 1157 | 2165 | 12.16 | 26.72 | 6.78 | 47.54 | 2.63 | 10.46 | 100.0 | 37.1 | 6.30 |
| 4 | 4.0 | 200/0 | 7604/181 | 0.67 | 117.2 | 5186.5 | 1126 | 2200 | 2248 | 26.41 | 44.28 | 9.31 | 1069.04 | 4.80 | 18.24 | 97.0 | 33.5 | 5.28 |
| 8 | 8.1 | 206/0 | 7606/171 | 0.69 | 112.2 | 5335.4 | 1169 | 2267 | 3287 | 58.83 | 84.72 | 18.34 | 1118.93 | 7.69 | 42.94 | 23.3 | 32.5 | 5.52 |
| 16 | 16.0 | 231/0 | 7604/182 | 0.77 | 130.7 | 5985.4 | 1208 | 3330 | 4408 | 103.56 | 154.67 | 19.86 | 2142.62 | 14.77 | 66.45 | 3.9 | 32.5 | 4.74 |
| 32 | 31.2 | 250/0 | 7605/161 | 0.83 | 133.1 | 6471.3 | 2215 | 4318 | 4436 | 214.22 | 294.35 | 23.91 | 3246.36 | 25.41 | 131.48 | 0.0 | 33.6 | 4.65 |

Server (vLLM /metrics, per request: queue, prefill and decode time; avg/max over the window) and device (Prometheus: DCGM or neuron-monitor on the serving node).

| conc | goodput req/s | req/s/device | $/1k req | $/1M total tok | queue ms | prefill ms | decode ms | running | waiting | KV cache % | preempt | prefix hit % | device util % | device mem GiB | power W | tok/J |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.48 | 0.48 | 1.29 | 0.166 | 0 | 1064 | 1011 | 1.0/1.0 | 0.0/0.0 | 1.2/1.6 | 0 | - | 98.2 | 80.8 | - | - |
| 2 | 0.62 | 0.62 | 1.00 | 0.129 | 10 | 1071 | 2107 | 2.0/2.0 | 0.0/1.0 | 2.6/3.1 | 0 | - | 98.2 | 80.8 | - | - |
| 4 | 0.65 | 0.67 | 0.93 | 0.119 | 62 | 1080 | 4754 | 3.9/4.0 | 0.0/1.0 | 5.5/6.2 | 0 | - | 98.2 | 80.8 | - | - |
| 8 | 0.16 | 0.69 | 0.90 | 0.116 | 137 | 1092 | 10259 | 7.9/8.0 | 0.1/1.0 | 11.4/12.3 | 0 | - | 98.3 | 81.0 | - | - |
| 16 | 0.03 | 0.77 | 0.80 | 0.103 | 539 | 1103 | 18853 | 15.7/16.0 | 0.3/3.0 | 23.0/24.3 | 0 | - | 98.2 | 81.0 | - | - |
| 32 | 0.00 | 0.83 | 0.74 | 0.096 | 2058 | 1115 | 35865 | 31.6/32.0 | 0.3/3.0 | 46.7/48.4 | 0 | - | 98.2 | 81.0 | - | - |
