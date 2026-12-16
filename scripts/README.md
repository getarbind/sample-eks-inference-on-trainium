# Scripts

Run these from the repo root on the host you use for the cluster (with `kubectl`,
`helm`, `jq` and the AWS CLI). Most of them read the exports from README
Section 1, Step 3 (`S3_BUCKET_NAME`, `AWS_REGION`, the image variables).

| Script | What it does |
|---|---|
| `longbench-v2-bench.sh` | Runs `longbench-v2-bench.py` as a Job in the cluster against the serving release `$CFG`, and uploads the results to S3 |
| `longbench-v2-bench.py` | The benchmark: LongBench v2 or UltraChat prompts at concurrency 1, 2, 4, 8, 16, 32, with latency, throughput, cost, server and device metrics |
| `longbench-v2-compare.py` | Compares two or more benchmark runs side by side, e.g. Trn2 vs GPU |
| `zip-s3-runs.sh` | Zips each benchmark run folder in S3 into `<release>/zips/<run>.zip` |
| `list-capacity-block-offerings.py` | Lists EC2 Capacity Block offerings (read-only) |
| `list-reserved-capacity-blocks.py` | Lists the Capacity Blocks you own (read-only) |
| `purchase-capacity-block.py` | Buys Capacity Block offerings (a non-refundable charge) |
| `bootstrap.sh` | Sets up a new EC2 host: swap and the packages the tools need |

## Run the benchmark: `longbench-v2-bench.sh`

The script starts a Job on a CPU node in the cluster. The Job sends requests
to the serving release `$CFG` at each concurrency level and uploads everything
to S3 after each level. The Job keeps running if your shell disconnects.

### Before you run it

- The release to benchmark is deployed and its pod is `Running`
  (`kubectl get pods -l app=$CFG`). A Trn2 release needs a warmup run first
  (README Section 2).
- The exports from README Section 1, Step 3: `S3_BUCKET_NAME`, `AWS_REGION`,
  and `VLLM_NEURON_IMAGE_PERF` (or `VLLM_NEURON_IMAGE`). The Job uses that
  image only for Python, so it also works for GPU releases. Use the same
  image for every run you compare.
- `kubectl`, `helm` and `jq` on the host.

### LongBench v2 (long prompts, about 7.6k tokens)

```bash
cd ~/sample-eks-inference-on-trainium
export CFG=gpt-oss-trn2-tp4-perf
export DATASET=s3://$S3_BUCKET_NAME/datasets/longbench-v2/   # or omit to download from Hugging Face
unset RUN_PREFIX

scripts/longbench-v2-bench.sh \
  --device-hourly-usd 2.23 \
  --duration 300 \
  --max-input-tokens 7616 \
  --max-tokens 1024 \
  --slo-ttft-ms 3000
```

Results: `s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/gpt-oss-trn2-tp4-perf/trn2-gptoss20b-longbench-<ts>/`.

### UltraChat 200k (short chat prompts)

Each request is the first user turn of a conversation. UltraChat has no
correct answers, so the accuracy columns are empty.

Save the test split as JSONL in S3, once:

```bash
pip install datasets   # if not installed
python3 -c "from datasets import load_dataset; load_dataset('HuggingFaceH4/ultrachat_200k', split='test_sft').to_json('ultrachat_test_sft.jsonl')"
aws s3 cp ultrachat_test_sft.jsonl s3://$S3_BUCKET_NAME/datasets/ultrachat200k/
```

Run it:

```bash
cd ~/sample-eks-inference-on-trainium
export CFG=gpt-oss-trn2-tp4-perf
export DATASET=s3://$S3_BUCKET_NAME/datasets/ultrachat200k/ultrachat_test_sft.jsonl
export RUN_PREFIX=trn2-gptoss20b-ultrachat     # else the folder is named ...-longbench-<ts>

scripts/longbench-v2-bench.sh \
  --device-hourly-usd 2.23 \
  --duration 300 \
  --max-input-tokens 1024 \
  --max-tokens 512
```

`DATASET` and `RUN_PREFIX` stay set in your shell. Unset them, or open a new
shell, before the next LongBench run.

### A GPU release

Use exactly the same flags as the Trn2 run you compare with. Change only the
release, the price per GPU-hour and, for UltraChat, the folder prefix:

```bash
export CFG=gpt-oss-p5-tp1
export RUN_PREFIX=p5-gptoss20b-ultrachat       # UltraChat only; LongBench: unset RUN_PREFIX
scripts/longbench-v2-bench.sh --device-hourly-usd <$ per GPU-hour> ...same flags...
```

### Settings

Flags after the script name go to `longbench-v2-bench.py`
(`python3 scripts/longbench-v2-bench.py --help` lists them all).

| Flag | Default | Meaning |
|---|---|---|
| `--device-hourly-usd` | the release's `bench.deviceHourlyUsd` | $ per hour of one device (Trainium2 device or GPU), for the cost columns |
| `--duration` | `300` | Seconds measured per level. `0` sends a fixed number of requests per level instead. |
| `--level-warmup` | `auto` | Seconds at the start of each level that aren't measured (auto: 30 s, or about one request cycle) |
| `--max-input-tokens` | `max_model_len - max_tokens - 64` | Prompt length cap. LongBench prompts are cut to it, and longer UltraChat prompts are skipped. Set it explicitly so runs on different servers get the same prompts. |
| `--max-tokens` | `512` | Max output tokens per request |
| `--slo-ttft-ms`, `--slo-tpot-ms` | `1000`, `50` | The latency SLA behind `within_slo_pct` and `goodput_rps` |
| `--ignore-eos` | off | Always generate `--max-tokens`, for a fixed output length |
| `--warmup` | `2` | Requests before the first level, not in the stats |

| Environment | Default | Meaning |
|---|---|---|
| `CFG` | (required) | The serving release to benchmark |
| `DATASET` | LongBench v2 from Hugging Face | A file, folder, zip, `s3://` or `https://` path |
| `CONCURRENCY` | `1,2,4,8,16,32` | The concurrency levels |
| `RUN_PREFIX` | `<accelerator>-<model>-longbench` | The S3 run folder name before the timestamp |
| `DEVICE_HOURLY_USD` | | Same as `--device-hourly-usd` |
| `PROMETHEUS_URL` | the cluster's kube-prometheus-stack | For device utilization, memory and power. `""` skips them. |

### Follow the run

The script prints the Job name and the S3 folder:

```bash
kubectl logs -f job/<job>                                    # progress
kubectl wait --for=condition=complete job/<job> --timeout=6h
aws s3 ls --recursive s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/$CFG/<run folder>/
```

With `--duration 300` and 6 levels, a run takes about 40 minutes. The pod may
sit in `ContainerCreating` for a few minutes first while the node pulls the
image. At the end, the log prints the summary tables (also in `summary.md`).
The Job is deleted 24 hours after it finishes, and the results stay in S3.

### Compare runs

```bash
python3 scripts/longbench-v2-compare.py \
  s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/gpt-oss-trn2-tp4-perf/<trn2 run folder>/ \
  s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/gpt-oss-p5-tp1/<gpu run folder>/ \
  --out trn2-vs-p5.md
```

The first run is the baseline for the ratio columns. Compare runs of the
same dataset. If the benchmark flags differ between the runs, `compare.md`
starts with a warning, because the numbers then don't compare.

## Benchmark results in S3

`longbench-v2-bench.sh` writes each run to its own folder:

```
s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/<release>/<accelerator>-<model>-<dataset>-<timestamp>/
  config.json              arguments, deployment (helm values, pod, node), server info
  prompts.jsonl            the prompts sent
  warmup.jsonl             the warmup requests (not in the stats)
  summary.csv, summary.md  one row per concurrency level
  c<N>/requests.jsonl      every request and response, with timings
  c<N>/summary.json, c<N>/server-samples.jsonl, c<N>/metrics-{before,after}.txt
```

For example, `.../gpt-oss-trn2-tp4-perf/trn2-gptoss20b-longbench-20261215T201757Z/`.

## Zip the run folders: `zip-s3-runs.sh`

The script zips every run folder of one release into a single file per run,
which is easier to download or share:

```
s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/<release>/zips/<run folder>.zip
```

**It never deletes or overwrites anything in S3.** Existing objects are only
read. A zip that already exists is skipped, so running it again only adds zips
for new runs. The only things it deletes are its own temporary copies on the
local disk.

### Run it

```bash
cd ~/sample-eks-inference-on-trainium
export S3_BUCKET_NAME=<bucket>          # e.g. from terraform output (README Section 1, Step 3)

# The runs of $CFG, or of gpt-oss-trn2-tp4-perf when CFG isn't set
scripts/zip-s3-runs.sh

# The runs of another release: pass its prefix
scripts/zip-s3-runs.sh benchmarks/longbench-v2/gpt-oss-p5-tp1
```

Output:

```
== trn2-gptoss20b-longbench-20261215T201757Z
== trn2-gptoss20b-ultrachat-20261216T080512Z
2026-12-16 10:02:11   12.3 MiB trn2-gptoss20b-longbench-20261215T201757Z.zip
2026-12-16 10:03:40    4.1 MiB trn2-gptoss20b-ultrachat-20261216T080512Z.zip
```

On a re-run, runs that are already zipped show
`== <run>: zips/<run>.zip already exists, skipped`.

### Before you run it

- **Wait for running benchmarks to finish.** A folder that a Job is still
  writing would be zipped incomplete, and later runs would skip it because its
  zip exists. Check with `kubectl get jobs -l app=longbench-v2-bench`.
- **Disk space.** Each run is downloaded to a temporary folder, zipped,
  uploaded, then removed, one run at a time. A LongBench run can be tens of MB
  because `requests.jsonl` holds every 7.6k-token prompt.
- **Tools.** It needs the AWS CLI and `zip` (it installs `zip` with `yum` if
  it's missing). `scripts/bootstrap.sh` installs both.
- If `chmod` was lost when copying the file to the host, run
  `chmod +x scripts/zip-s3-runs.sh` or use `bash scripts/zip-s3-runs.sh`.

### Download and open a zip

```bash
aws s3 cp s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/gpt-oss-trn2-tp4-perf/zips/<run>.zip .
unzip <run>.zip
cat <run>/summary.md
```

### Re-create a zip

The script never overwrites a zip. If one is incomplete, for example because
it was made while the run was still in progress, delete that one zip yourself,
then run the script again:

```bash
aws s3 rm s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/<release>/zips/<run>.zip
scripts/zip-s3-runs.sh benchmarks/longbench-v2/<release>
```
