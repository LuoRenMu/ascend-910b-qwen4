#!/usr/bin/env bash
set -euo pipefail
P=/root/qwen4-vllm/bf16-dp2-opt
IMAGE=quay.io/ascend/vllm-ascend:v0.35.0rc1

# Stop any previous dual-card containers or router
pkill -f "$P/router.py" >/dev/null 2>&1 || true
docker rm -f vllm-ascend-qwen4-bf16-tp2 vllm-ascend-qwen4-bf16-tp2-opt vllm-ascend-qwen4-bf16-dp2-opt qwen4-bf16-w0 qwen4-bf16-w1 qwen4-bf16-router >/dev/null 2>&1 || true

# Separate caches so workers never race on Triton/Torch compile cache
mkdir -p "$P/cache_w0" "$P/cache_w1"
if [ ! -d "$P/cache_w0/vllm" ] && [ -d "$P/cache" ]; then
  cp -a "$P/cache/." "$P/cache_w0/"
fi
if [ ! -d "$P/cache_w1/vllm" ] && [ -d "$P/cache" ]; then
  cp -a "$P/cache/." "$P/cache_w1/"
fi

launch_worker() {
  local name=$1 npu=$2 cpus=$3 port=$4 cache=$5
  docker run -d --name "$name" --label service=qwen4-bf16-dual \
    --net=host --shm-size=64g \
    --cpuset-cpus="$cpus" --cpuset-mems=0 \
    --device="/dev/davinci${npu}" \
    --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    --mount type=bind,source=/usr/local/Ascend/ascend-toolkit/8.2.RC1/opp/Ascend/aicpu,target=/usr/local/Ascend/cann-9.3.0.P253/opp/Ascend/aicpu,readonly \
    --mount type=bind,source=/root/models/Qwen4-35B-A3B-bf16,target=/models/Qwen4-35B-A3B-bf16,readonly \
    -v "$P/core.py:/vllm-workspace/vllm/vllm/v1/engine/core.py:ro" \
    -v "$P/aclgraph.py:/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/spec_decode/target_dependent_ar/aclgraph.py:ro" \
    -v "$P/vote214.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/vote214.py:ro" \
    -v "$P/fixture/rejection_sampler.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:ro" \
    -v "$P/fixture/call214.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/call214.py:ro" \
    -v "$P/fixture/pick214.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/pick214.py:ro" \
    -v "$P/address214.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/address214.py:ro" \
    -v "$P/group214.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/group214.py:ro" \
    -v "$P/qsa.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py:ro" \
    -v "$P/fused_moe.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py:ro" \
    -v "$P/split214.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/split214.py:ro" \
    -v "$P/shared_experts.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:ro" \
    -v "$P/runner.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/model_runner.py:ro" \
    -v "$P/rotor214.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/eagle/rotor214.py:ro" \
    -v "$P/fourhead.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/eagle/fourhead.py:ro" \
    -v "$P/utils.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/eagle/utils.py:ro" \
    -v "$P/speculator.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/speculator.py:ro" \
    -v "$P/linear.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/linear.py:ro" \
    -v "$P/routed_experts.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/routed_experts.py:ro" \
    -v "$P/token_dispatcher.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:ro" \
    -v "$P/guarded214.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/guarded214.py:ro" \
    -v "$P/hc_fused.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/hc_fused.py:ro" \
    -v "$P/strict.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/strict214.py:ro" \
    -v "$P/join214.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/join214.py:ro" \
    -v "$P/hook214.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/hook214.py:ro" \
    -v "$P/model.py:/vllm-workspace/vllm/vllm/models/qwen4_exp/amd/model.py:ro" \
    -v "$cache:/root/.cache" \
    -v "$P/comm.sh:/opt/qwen4/comm.sh:ro" \
    -v "$P/serve_worker_mtp2.sh:/opt/qwen4/serve.sh:ro" \
    -e ASCEND_VISIBLE_DEVICES="$npu" \
    -e WORKER_PORT="$port" \
    -e WORKER_CPUS="$cpus" \
    -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 \
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    --ulimit memlock=-1:-1 --log-opt max-size=25m --log-opt max-file=2 \
    "$IMAGE" bash /opt/qwen4/serve.sh
}

launch_worker qwen4-bf16-w0 3 0-15 8001 "$P/cache_w0"
launch_worker qwen4-bf16-w1 4 16-31 8002 "$P/cache_w1"

echo "Waiting for qwen4-bf16-w0 (:8001, NPU 3, cores 0-15) and qwen4-bf16-w1 (:8002, NPU 4, cores 16-31)..."
for i in $(seq 1 300); do
  ok0=0; ok1=0
  curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1 && ok0=1
  curl -sf http://127.0.0.1:8002/health >/dev/null 2>&1 && ok1=1
  if [ "$ok0" -eq 1 ] && [ "$ok1" -eq 1 ]; then
    echo "BOTH WORKERS READY after $((i*3))s!"
    docker run -d --name qwen4-bf16-router --label service=qwen4-bf16-dual --restart=unless-stopped \
      --net=host --cpuset-cpus=0-31 --cpuset-mems=0 \
      -v "$P/router.py:/opt/router.py:ro" --entrypoint python3 "$IMAGE" /opt/router.py 8000 >/dev/null
    sleep 1
    curl -sf http://127.0.0.1:8000/health && echo "ROUTER READY on 0.0.0.0:8000!"
    exit 0
  fi
  sleep 3
done
echo "TIMEOUT waiting for workers!"
docker logs --tail 30 qwen4-bf16-w0
docker logs --tail 30 qwen4-bf16-w1
exit 1
