#!/usr/bin/env bash
set -eo pipefail
source /opt/qwen4/comm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

PORT="${PORT:-18132}"
CPU_CORES="${CPU_CORES:-32-47}"

exec taskset -c "$CPU_CORES" vllm serve /models/Qwen4-35B-A3B-w4a8 \
  --host 0.0.0.0 --port "$PORT" \
  --served-model-name qwen4 Qwen4-35B-A3B \
  --trust-remote-code --dtype bfloat16 --quantization ascend \
  --tensor-parallel-size 1 --max-model-len 65536 \
  --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 --enable-prefix-caching --async-scheduling \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --no-numa-bind \
  --additional-config '{"enable_cpu_binding":false,"multistream_overlap_shared_expert":false,"weight_nz_mode":2}'
