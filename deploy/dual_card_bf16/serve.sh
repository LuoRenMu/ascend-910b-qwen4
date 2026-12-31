#!/usr/bin/env bash
set -eo pipefail
source /opt/qwen4/comm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec taskset -c 0-31 vllm serve /models/Qwen4-35B-A3B-bf16 \
  --host 0.0.0.0 --port 8000 \
  --served-model-name qwen4-bf16 Qwen4-35B-A3B-bf16 \
  --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 2 --enable-expert-parallel \
  --max-model-len 65536 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 --enable-prefix-caching --async-scheduling \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --no-numa-bind --additional-config '{"enable_cpu_binding":false,"weight_nz_mode":2}'
