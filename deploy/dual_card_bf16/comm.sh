#!/usr/bin/env bash
export HCCL_INTRA_PCIE_ENABLE=1 HCCL_INTRA_ROCE_ENABLE=0
QWEN4_HOST_IP=$(python3 - <<'PYIP'
import fcntl, socket, struct
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
    print(socket.inet_ntoa(fcntl.ioctl(s.fileno(),0x8915,struct.pack('256s',b'enp125s0f1'))[20:24]))
PYIP
)
export HCCL_IF_IP="$QWEN4_HOST_IP" HCCL_SOCKET_IFNAME=enp125s0f1
export GLOO_SOCKET_IFNAME=enp125s0f1 VLLM_HOST_IP="$QWEN4_HOST_IP"
export ASCEND_RT_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1 HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_OP_EXPANSION_MODE=AIV
