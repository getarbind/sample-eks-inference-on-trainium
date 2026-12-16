#!/bin/bash
# Zip each run folder under an S3 prefix into <prefix>/zips/<folder>.zip, e.g.
# the longbench-v2-bench.sh runs of one release. Never deletes or overwrites
# anything in S3: existing objects are only read, and a zip that already exists
# is skipped (so re-running adds zips for new runs only). Don't run it while a
# benchmark is still writing a folder: that folder's zip would be incomplete.
#
# Usage (with the AWS CLI and zip; installs zip with yum if missing):
#   scripts/zip-s3-runs.sh [prefix]
#   e.g. scripts/zip-s3-runs.sh benchmarks/longbench-v2/gpt-oss-p5-tp1
# Environment:
#   S3_BUCKET_NAME   the bucket (README Section 1, Step 3)
# Default prefix: benchmarks/longbench-v2/$CFG, else .../gpt-oss-trn2-tp4-perf.
set -euo pipefail

: "${S3_BUCKET_NAME:?export S3_BUCKET_NAME (README Section 1, Step 3)}"
prefix="${1:-benchmarks/longbench-v2/${CFG:-gpt-oss-trn2-tp4-perf}}"
prefix="${prefix%/}"
base="s3://$S3_BUCKET_NAME/$prefix"
command -v zip >/dev/null || sudo yum install -y zip

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT  # local copies only
for d in $(aws s3 ls "$base/" | awk '$1=="PRE"{print $2}' | tr -d /); do
  [ "$d" = zips ] && continue
  if aws s3 ls "$base/zips/$d.zip" >/dev/null 2>&1; then
    echo "== $d: zips/$d.zip already exists, skipped"
    continue
  fi
  echo "== $d"
  aws s3 cp --recursive --only-show-errors "$base/$d/" "$work/$d/"
  (cd "$work" && zip -qr "$d.zip" "$d")
  aws s3 cp --only-show-errors "$work/$d.zip" "$base/zips/$d.zip"
  rm -rf "${work:?}/$d" "$work/$d.zip"
done
aws s3 ls --human-readable "$base/zips/" || echo "No run folders under $base/"
