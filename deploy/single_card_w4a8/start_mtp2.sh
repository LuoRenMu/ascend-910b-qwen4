#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
NPU_ID="${NPU_ID:-2}"
CPU_CORES="${CPU_CORES:-48-63}"
PORT="${PORT:-18132}"
MODEL_DIR="${MODEL_DIR:-/root/models/Qwen4-35B-A3B-w4a8}"
IMAGE="${IMAGE:-quay.io/ascend/vllm-ascend:v0.35.0rc1}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-opt-mtp2}"
CACHE_DIR="${CACHE_DIR:-$REPO_DIR/.cache/mtp2}"
AICPU_DIR="${AICPU_DIR:-/usr/local/Ascend/ascend-toolkit/8.2.RC1/opp/Ascend/aicpu}"

mkdir -p "$CACHE_DIR"
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

VLLM_P="$REPO_DIR/patches/vllm"
ASCEND_P="$REPO_DIR/patches/vllm_ascend"
GMM1_P="$REPO_DIR/kernels/grouped_matmul_swiglu_quant_v2/bin"
GMM2_P="$REPO_DIR/kernels/grouped_matmul_v2/bin"
DEPLOY_P="$REPO_DIR/deploy/single_card_w4a8"

docker run -d --name "$CONTAINER_NAME" --label service="qwen4-opt-mtp2" \
  --net=host --shm-size=128g \
  --device="/dev/davinci${NPU_ID}" \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  --mount type=bind,source="$AICPU_DIR",target=/usr/local/Ascend/cann-9.3.0.P253/opp/Ascend/aicpu,readonly \
  --mount type=bind,source="$MODEL_DIR",target=/models/Qwen4-35B-A3B-w4a8,readonly \
  -e ASCEND_VISIBLE_DEVICES="$NPU_ID" -e PORT="$PORT" -e CPU_CORES="$CPU_CORES" \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  --ulimit memlock=-1:-1 --log-opt max-size=25m --log-opt max-file=2 \
  -v "$GMM1_P/GroupedMatmulSwigluQuantV2_fa3d6d3de6e1f32e170e39d2ddd3a20e.o:/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend910b/grouped_matmul_swiglu_quant_v2/GroupedMatmulSwigluQuantV2_fa3d6d3de6e1f32e170e39d2ddd3a20e.o:ro" \
  -v "$GMM1_P/deployed.json:/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend910b/grouped_matmul_swiglu_quant_v2/GroupedMatmulSwigluQuantV2_fa3d6d3de6e1f32e170e39d2ddd3a20e.json:ro" \
  -v "$GMM2_P/GroupedMatmul_a0be48d01b162435398ed52e1b6182d4.o:/usr/local/Ascend/cann-9.3.0.P253/opp/built-in/op_impl/ai_core/tbe/kernel/ascend910b/ops_transformer/grouped_matmul/GroupedMatmul_a0be48d01b162435398ed52e1b6182d4.o:ro" \
  -v "$GMM2_P/deployed.json:/usr/local/Ascend/cann-9.3.0.P253/opp/built-in/op_impl/ai_core/tbe/kernel/ascend910b/ops_transformer/grouped_matmul/GroupedMatmul_a0be48d01b162435398ed52e1b6182d4.json:ro" \
  -v "$VLLM_P/core.py:/vllm-workspace/vllm/vllm/v1/engine/core.py:ro" \
  -v "$VLLM_P/runner.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/model_runner.py:ro" \
  -v "$VLLM_P/model.py:/vllm-workspace/vllm/vllm/models/qwen4_exp/amd/model.py:ro" \
  -v "$VLLM_P/speculator.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/speculator.py:ro" \
  -v "$VLLM_P/utils.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/eagle/utils.py:ro" \
  -v "$VLLM_P/vote214.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/vote214.py:ro" \
  -v "$VLLM_P/fourhead.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/eagle/fourhead.py:ro" \
  -v "$VLLM_P/rotor214.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/eagle/rotor214.py:ro" \
  -v "$VLLM_P/fixture/rejection_sampler.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:ro" \
  -v "$VLLM_P/fixture/call214.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/call214.py:ro" \
  -v "$VLLM_P/fixture/pick214.py:/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/pick214.py:ro" \
  -v "$ASCEND_P/aclgraph.py:/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/spec_decode/target_dependent_ar/aclgraph.py:ro" \
  -v "$ASCEND_P/address214.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/address214.py:ro" \
  -v "$ASCEND_P/group214.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/group214.py:ro" \
  -v "$ASCEND_P/qsa.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py:ro" \
  -v "$ASCEND_P/fused_moe.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py:ro" \
  -v "$ASCEND_P/split214.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/split214.py:ro" \
  -v "$ASCEND_P/shared_experts.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:ro" \
  -v "$ASCEND_P/token_dispatcher.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:ro" \
  -v "$ASCEND_P/guarded214.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/fused_moe/guarded214.py:ro" \
  -v "$ASCEND_P/linear.py:/vllm-workspace/vllm-ascend/vllm_ascend/ops/linear.py:ro" \
  -v "$ASCEND_P/w4a8.py:/vllm-workspace/vllm-ascend/vllm_ascend/quantization/methods/w4a8/w4a8.py:ro" \
  -v "$ASCEND_P/hc_fused.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/hc_fused.py:ro" \
  -v "$ASCEND_P/strict.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/strict214.py:ro" \
  -v "$ASCEND_P/join214.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/join214.py:ro" \
  -v "$ASCEND_P/hook214.py:/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/hook214.py:ro" \
  -v "$CACHE_DIR:/root/.cache" \
  -v "$DEPLOY_P/comm.sh:/opt/qwen4/comm.sh:ro" \
  -v "$DEPLOY_P/serve_mtp2.sh:/opt/qwen4/serve.sh:ro" \
  "$IMAGE" bash /opt/qwen4/serve.sh

echo "Started $CONTAINER_NAME on NPU $NPU_ID (cores $CPU_CORES), waiting for http://127.0.0.1:${PORT}/health ..."
for i in $(seq 1 180); do
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "ERROR: $CONTAINER_NAME exited!"
    docker logs --tail 50 "$CONTAINER_NAME"
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "READY after $((i*3))s!"
    exit 0
  fi
  sleep 3
done
echo "TIMEOUT waiting for health!"
exit 1
