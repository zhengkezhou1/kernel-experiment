#!/usr/bin/env bash
set -euo pipefail

EXP_ID="${1:?Usage: $0 <exp_id>}"
OUT_DIR=".analysis/${EXP_ID}"
mkdir -p "$OUT_DIR"

TMP_YAML=$(mktemp /tmp/fetch-llo.XXXXXX.yaml)
trap 'rm -f "$TMP_YAML"' EXIT
sed "s/^exp_id:.*/exp_id: ${EXP_ID}/" config/fetch.yaml > "$TMP_YAML"

ANALYSIS_ID=$(falcon workflow analysis create -f "$TMP_YAML" | awk '/^analysis_id:/ {print $2}')
falcon workflow analysis wait "$ANALYSIS_ID" --timeout 10m
falcon analysis cat "$ANALYSIS_ID" llo.tar.gz.b64 | base64 -d | tar -xzf - -C "$OUT_DIR"

echo "Saved to ${OUT_DIR} (llo/ and hlo/)"
