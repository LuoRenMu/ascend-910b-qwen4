#!/usr/bin/env bash
set -euo pipefail
P="$(cd "$(dirname "$0")" && pwd)"
name=vllm-ascend-qwen4-bf16-tp2
IMAGE=quay.io/ascend/vllm-ascend:v0.35.0rc1

docker rm -f "$name" >/dev/null 2>&1 || true

docker run -d --name "$name" --label service=qwen4-bf16-tp2 \
  --net=host --shm-size=128g \
  --cpuset-cpus=0-31 --cpuset-mems=0 \
  --device=/dev/davinci3 --device=/dev/davinci4 \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  --mount type=bind,source=/usr/local/Ascend/ascend-toolkit/8.2.RC1/opp/Ascend/aicpu,target=/usr/local/Ascend/cann-9.3.0.P253/opp/Ascend/aicpu,readonly \
  --mount type=bind,source=/root/models/Qwen4-35B-A3B-bf16,target=/models/Qwen4-35B-A3B-bf16,readonly \
  -v "$P/cache:/root/.cache" \
  -v "$P/comm.sh:/opt/qwen4/comm.sh:ro" \
  -v "$P/serve.sh:/opt/qwen4/serve.sh:ro" \
  -e ASCEND_VISIBLE_DEVICES=3,4 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  --ulimit memlock=-1:-1 --log-opt max-size=25m --log-opt max-file=2 \
  "$IMAGE" bash /opt/qwen4/serve.sh

echo "Container $name started on NPU 3 & NPU 4 (CPU 0 / NUMA 0, cores 0-31). Waiting for readiness on :8000..."
for i in $(seq 1 180); do
  if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
    echo "ERROR: $name exited!"
    docker logs --tail 60 "$name"
    exit 1
  fi
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "READY after $((i*3))s!"
    docker logs --tail 20 "$name"
    exit 0
  fi
  sleep 3
done
echo "TIMEOUT waiting for health!"
docker logs --tail 40 "$name"
exit 1
