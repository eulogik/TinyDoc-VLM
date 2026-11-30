#!/usr/bin/env bash
# Run the real Portuguese probe with a macOS memory watchdog.
#
# Usage:
#   scripts/run_pt_probe.sh <tag> <manifest> [num_predict] [limit]
#
# Set TINYDOC_MODEL to override the reader (default qwen3-vl:2b-instruct), e.g.
#   TINYDOC_MODEL=qwen2.5vl:3b scripts/run_pt_probe.sh pt_holdout100_ab_3b ...
#
# The watchdog checks free+inactive+speculative memory every 10 s and kills the
# runner below TINYDOC_MIN_FREE_MB (default 800). This is a 16 GB M4; sustained
# 7B-on-MPS generation has crashed it before, and the 2B multipage run hit
# Ollama HTTP 500 under memory pressure.
set -euo pipefail
export PATH="/opt/homebrew/bin:$PATH"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${1:?usage: run_pt_probe.sh <tag> <manifest> [num_predict] [limit]}"
MANIFEST="${2:?usage: run_pt_probe.sh <tag> <manifest> [num_predict] [limit]}"
NUM_PREDICT="${3:-2048}"
LIMIT="${4:-0}"

RESULTS="$ROOT/evaluation/invoice/results"
ROWS="$RESULTS/rows_invoice_${TAG}.jsonl"
PREDS="$RESULTS/preds_invoice_${TAG}.json"
LOG="$RESULTS/run_${TAG}.log"
MIN_FREE_MB="${TINYDOC_MIN_FREE_MB:-800}"
PROMPT_VERSION="${TINYDOC_PROMPT_VERSION:-1}"
MODEL="${TINYDOC_MODEL:-qwen3-vl:2b-instruct}"
PAGESIZE="$(sysctl -n hw.pagesize)"

mkdir -p "$RESULTS"
: >"$LOG"

ARGS=(
  python3 "$ROOT/evaluation/invoice/run_invoice_pagewise.py"
  --manifest "$MANIFEST"
  --model "$MODEL"
  --out "$ROWS"
  --preds "$PREDS"
  --prompt-version "$PROMPT_VERSION"
  --num-ctx "${TINYDOC_OLLAMA_NUM_CTX:-8192}"
  --num-predict "$NUM_PREDICT"
  --timeout "${TINYDOC_OLLAMA_TIMEOUT:-600}"
)
if [ "$LIMIT" -gt 0 ]; then
  ARGS+=(--limit "$LIMIT")
fi
if [ "${TINYDOC_RESUME:-0}" = "1" ]; then
  ARGS+=(--resume)
fi
if [ "${TINYDOC_RETRY_TAX_PX:-0}" -gt 0 ]; then
  ARGS+=(
    --retry-tax-px "$TINYDOC_RETRY_TAX_PX"
    --retry-images "${TINYDOC_RETRY_IMAGES:?set TINYDOC_RETRY_IMAGES to the prepared directory}"
    --preds-first-pass "$RESULTS/preds_invoice_${TAG}_first_pass.json"
  )
fi

"${ARGS[@]}" >>"$LOG" 2>&1 &
PID=$!

cleanup() {
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "run tag=$TAG pid=$PID model=$MODEL min_free_mb=$MIN_FREE_MB" | tee -a "$LOG"
while kill -0 "$PID" 2>/dev/null; do
  FREE_MB="$(vm_stat | awk -v ps="$PAGESIZE" '
    /Pages free/        {gsub(/\./,"",$3); free=$3}
    /Pages inactive/    {gsub(/\./,"",$3); inactive=$3}
    /Pages speculative/ {gsub(/\./,"",$3); spec=$3}
    END {printf "%d", (free+inactive+spec)*ps/1048576}
  ')"
  if [ "$FREE_MB" -lt "$MIN_FREE_MB" ]; then
    # Give a just-finished runner a moment to exit; killing it after it has
    # written every row would turn a successful run into a false failure.
    sleep 5
    if ! kill -0 "$PID" 2>/dev/null; then
      break
    fi
    {
      echo "watchdog: free=${FREE_MB}MB below ${MIN_FREE_MB}MB; killing runner"
      vm_stat | head -8
      ps -o pid,rss,comm -p "$PID" || true
    } | tee -a "$LOG"
    kill "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    exit 3
  fi
  sleep 10
done

if wait "$PID"; then
  echo "run complete tag=$TAG rows=$ROWS preds=$PREDS" | tee -a "$LOG"
else
  rc=$?
  echo "run failed tag=$TAG rc=$rc rows=$ROWS" | tee -a "$LOG"
  exit "$rc"
fi
