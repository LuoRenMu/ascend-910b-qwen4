#!/usr/bin/env bash
set -eo pipefail
source /opt/qwen4/comm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export ASCEND_RT_VISIBLE_DEVICES=0
PORT="${WORKER_PORT:-8001}"
CPUS="${WORKER_CPUS:-0-15}"
exec taskset -c "$CPUS" vllm serve /models/Qwen4-35B-A3B-bf16 \
  --host 127.0.0.1 --port "$PORT" \
  --served-model-name qwen4-bf16 Qwen4-35B-A3B-bf16 \
  --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len 65536 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 --enable-prefix-caching --async-scheduling \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --no-numa-bind \
  --additional-config '{"enable_cpu_binding":false,"weight_nz_mode":2}'
