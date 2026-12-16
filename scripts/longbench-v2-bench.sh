#!/bin/bash
# Run scripts/longbench-v2-bench.py as a Job in the cluster, against the serving
# release $CFG (http://$CFG.default.svc.cluster.local:8080). The Job runs on the
# x86 CPU node pool as s3-writer, so it outlives your shell and uploads the
# results to s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/$CFG/$RUN_PREFIX-<timestamp>/.
# Works the same for Neuron and GPU releases: run it once per release, with the
# same arguments, then compare with scripts/longbench-v2-compare.py.
#
# Usage (from the repo root, with README Section 1 Step 3's exports and CFG set):
#   scripts/longbench-v2-bench.sh [extra longbench-v2-bench.py arguments]
#   e.g. scripts/longbench-v2-bench.sh --duration 300 --max-input-tokens 7616 --slo-ttft-ms 3000
# Environment:
#   DATASET            the dataset (default: the script's, Hugging Face); e.g. the
#                      copy in s3://$S3_BUCKET_NAME/datasets/longbench-v2/
#   CONCURRENCY        default 1,2,4,8,16,32
#   RUN_PREFIX         S3 run folder prefix (default <accelerator>-<model>-longbench,
#                      e.g. trn2-gptoss20b-longbench or p5-gptoss20b-longbench)
#   DEVICE_HOURLY_USD  $/hr of one device (default: the release's bench.deviceHourlyUsd)
#   PROMETHEUS_URL     for device utilization/memory/power (default: the cluster's
#                      kube-prometheus-stack; "" to skip)
#   BENCH_IMAGE        default $VLLM_NEURON_IMAGE_PERF, else $VLLM_NEURON_IMAGE (has python, httpx, aws);
#                      keep the same one for every release you compare
set -euo pipefail

: "${CFG:?export CFG (the serving release to benchmark)}"
: "${S3_BUCKET_NAME:?export S3_BUCKET_NAME (README Section 1, Step 3)}"
: "${AWS_REGION:?export AWS_REGION (README Section 1, Step 3)}"
image="${BENCH_IMAGE:-${VLLM_NEURON_IMAGE_PERF:-${VLLM_NEURON_IMAGE:?export VLLM_NEURON_IMAGE_PERF or BENCH_IMAGE}}}"
prometheus="${PROMETHEUS_URL-http://kube-prometheus-stack-prometheus.monitoring:9090}"
ts=$(date -u +%Y%m%dT%H%M%SZ)
job=$(echo "lb2-$CFG" | cut -c1-45 | sed 's/-*$//')-$(echo "$ts" | tr 'A-Z' 'a-z')
here=$(cd "$(dirname "$0")" && pwd)
q() { printf '%s' "$1" | jq -Rs .; }  # a JSON (= YAML) string

kubectl get svc "$CFG" >/dev/null  # the endpoint must be deployed

# What is being measured, for config.json: the release's values, the serving
# pod (image, vLLM arguments) and its node (instance type, capacity type).
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pod=$(kubectl get pod -l "app=$CFG" --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
node=$(kubectl get pod "$pod" -o jsonpath='{.spec.nodeName}')
jq -n --arg release "$CFG" \
  --argjson values "$(helm get values "$CFG" -a -o json 2>/dev/null || echo null)" \
  --argjson pod "$(kubectl get pod "$pod" -o json | jq '{name: .metadata.name, start_time: .status.startTime,
      image: .spec.containers[0].image, image_id: .status.containerStatuses[0].imageID,
      command: .spec.containers[0].command, args: .spec.containers[0].args, resources: .spec.containers[0].resources}')" \
  --argjson node "$(kubectl get node "$node" -o json | jq '{name: .metadata.name, provider_id: .spec.providerID,
      instance_type: .metadata.labels["node.kubernetes.io/instance-type"],
      capacity_type: .metadata.labels["karpenter.sh/capacity-type"], nodepool: .metadata.labels["karpenter.sh/nodepool"],
      zone: .metadata.labels["topology.kubernetes.io/zone"], kubelet: .status.nodeInfo.kubeletVersion,
      kernel: .status.nodeInfo.kernelVersion, os_image: .status.nodeInfo.osImage}')" \
  '{release: $release, values: $values, pod: $pod, node: $node}' > "$tmp/deployment.json"
echo "Serving pod $pod on $node ($(jq -r '.node.instance_type' "$tmp/deployment.json"))"

# Run folder <accelerator>-<model>-longbench-<ts>, e.g. trn2-gptoss20b-longbench-20261215T101500Z:
# trn2 for Neuron, else the instance family (p5, g6e); the model without punctuation.
if [ -z "${RUN_PREFIX:-}" ]; then
  accel=$(jq -r 'if .values.hardware == "neuron" then "trn2" else (.node.instance_type // "gpu" | split(".")[0]) end' "$tmp/deployment.json")
  model=$(jq -r '.values.model // "model"' "$tmp/deployment.json" | tr -cd 'A-Za-z0-9' | tr 'A-Z' 'a-z')
  RUN_PREFIX="$accel-$model-longbench"
fi
s3_uri="s3://$S3_BUCKET_NAME/benchmarks/longbench-v2/$CFG/$RUN_PREFIX-$ts/"

extra=""
for a in "$@"; do extra+=" $(printf '%q' "$a")"; done
args="--base-url http://$CFG.default.svc.cluster.local:8080 --out /results --s3-uri $s3_uri"
args+=" --label $CFG --deployment-info /bench/deployment.json --concurrency ${CONCURRENCY:-1,2,4,8,16,32}"
[ -n "$prometheus" ] && args+=" --prometheus-url $prometheus"
[ -n "${DEVICE_HOURLY_USD:-}" ] && args+=" --device-hourly-usd $DEVICE_HOURLY_USD"
[ -n "${DATASET:-}" ] && args+=" --dataset $(printf '%q' "$DATASET")"

kubectl create configmap "$job" --from-file=longbench-v2-bench.py="$here/longbench-v2-bench.py" \
  --from-file=deployment.json="$tmp/deployment.json"
kubectl apply -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: $job
  labels: {app: longbench-v2-bench, release: $CFG}
spec:
  backoffLimit: 0
  ttlSecondsAfterFinished: 86400
  template:
    metadata:
      labels: {app: longbench-v2-bench, release: $CFG, job: $job}
      annotations:
        karpenter.sh/do-not-disrupt: "true"
    spec:
      restartPolicy: Never
      serviceAccountName: s3-writer
      nodeSelector: {karpenter.sh/nodepool: x86-cpu-karpenter}
      tolerations: [{key: karpenter, operator: Exists, effect: NoSchedule}]
      containers:
        - name: bench
          image: $image
          command: ["/bin/bash", "-c"]
          args: [$(q "exec python3 -u /bench/longbench-v2-bench.py $args$extra")]
          env:
            - {name: AWS_REGION, value: $(q "$AWS_REGION")}
          resources:
            requests: {cpu: "4", memory: 16Gi}
            limits: {memory: 16Gi}
          volumeMounts:
            - {name: bench, mountPath: /bench}
            - {name: results, mountPath: /results}
      volumes:
        - name: bench
          configMap: {name: $job}
        - name: results
          emptyDir: {}
EOF

cat <<EOF

Job $job started. Results: $s3_uri
  kubectl logs -f job/$job
  kubectl wait --for=condition=complete job/$job --timeout=6h
  aws s3 ls --recursive $s3_uri
EOF
