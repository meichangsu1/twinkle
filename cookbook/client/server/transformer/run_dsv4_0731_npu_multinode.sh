#!/usr/bin/env bash
set -euo pipefail

# Start a two-node Ascend A3 Ray cluster and launch the 32-NPU Twinkle server.
#
# On both nodes, export DSV4_MODEL_ID (full local BF16 checkpoint) and
# TWINKLE_DEFAULT_SAVE_DIR (shared writable checkpoint directory).
# Head node (starts Ray, waits for the worker, then launches Twinkle Server):
#   HEAD_IP=10.0.0.10 NODE_IP=10.0.0.10 NETWORK_IFACE=eth0 \
#     bash run_dsv4_0731_npu_multinode.sh head
#
# Worker node (joins Ray and exits, leaving the Ray daemon running):
#   HEAD_IP=10.0.0.10 NODE_IP=10.0.0.11 NETWORK_IFACE=eth0 \
#     bash run_dsv4_0731_npu_multinode.sh worker
#
# Set RESET_RAY=1 when intentionally replacing an existing local Ray runtime.

ROLE="${1:-}"
if [[ "$ROLE" != "head" && "$ROLE" != "worker" ]]; then
    echo "Usage: HEAD_IP=<head-ip> NODE_IP=<this-node-ip> NETWORK_IFACE=<iface> $0 {head|worker}" >&2
    exit 2
fi

: "${HEAD_IP:?Set HEAD_IP to the Ray head node IP}"
: "${NODE_IP:?Set NODE_IP to this node IP}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"
CONFIG_PATH="$SCRIPT_DIR/server_config_dsv4_0731_npu_multinode.yaml"
: "${DSV4_MODEL_ID:?Set DSV4_MODEL_ID to the full local BF16 checkpoint directory}"
: "${TWINKLE_DEFAULT_SAVE_DIR:?Set TWINKLE_DEFAULT_SAVE_DIR to the shared checkpoint directory}"

export DSV4_NNODES="${DSV4_NNODES:-2}" DSV4_NPUS_PER_NODE="${DSV4_NPUS_PER_NODE:-16}"
NNODES="$DSV4_NNODES"
NPU_PER_NODE="$DSV4_NPUS_PER_NODE"
if ! [[ $NNODES =~ ^[1-9][0-9]*$ && $NPU_PER_NODE =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected positive integers for DSV4_NNODES and DSV4_NPUS_PER_NODE" >&2
    exit 2
fi
export DSV4_NPUS=$((NPU_PER_NODE * NNODES)) DSV4_MAX_INPUT_TOKENS=$((2048 * NPU_PER_NODE * NNODES))
RAY_PORT="${RAY_PORT:-6379}"
RAY_CPUS_PER_NODE="${TWINKLE_RAY_CPUS:-$(nproc)}"
CLUSTER_WAIT_SECONDS="${CLUSTER_WAIT_SECONDS:-1800}"
NETWORK_IFACE="${NETWORK_IFACE:-eth0}"

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    set +u
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -u
fi

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR/twinkle_cs/server/src${PYTHONPATH:+:$PYTHONPATH}"
# Ray assigns device masks to allocation probes; Twinkle pins each training actor afterwards.
unset RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES
export TWINKLE_TRUST_REMOTE_CODE=1
export TWINKLE_FAIL_FAST=1
export TOKENIZERS_PARALLELISM=true
export GLOO_SOCKET_IFNAME="$NETWORK_IFACE"
export HCCL_SOCKET_IFNAME="$NETWORK_IFACE"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-0}"
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-20000}"

if [[ $DSV4_MODEL_ID != /* || $TWINKLE_DEFAULT_SAVE_DIR != /* ]]; then
    echo "Use absolute paths for the model and shared checkpoint output on both nodes" >&2
    exit 2
fi
mkdir -p -- "$TWINKLE_DEFAULT_SAVE_DIR"
test -w "$TWINKLE_DEFAULT_SAVE_DIR"
python3 -m twinkle_server check-config --config "$CONFIG_PATH"
python3 - "$NPU_PER_NODE" "$DSV4_MODEL_ID" <<'CHECK'
import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

expected = int(sys.argv[1])
root = Path(sys.argv[2])
config = json.loads((root / "config.json").read_text())
text_config = config.get("text_config") or config
layers = text_config["num_hidden_layers"]
if layers <= 4:
    raise SystemExit(f"Expected the full BF16 checkpoint, found {layers} layers in {root}")
if not torch.npu.is_available() or torch.npu.device_count() < expected:
    raise SystemExit(f"Expected {expected} visible NPUs, found {torch.npu.device_count()}")
print(f"Ascend check passed: {torch.npu.device_count()} visible NPUs, {root} has {layers} layers")
CHECK

if [[ "${RESET_RAY:-0}" == "1" ]]; then
    ray stop --force || true
fi

if env -u RAY_ADDRESS ray status --address=auto >/dev/null 2>&1; then
    echo "Ray is already running on this node; set RESET_RAY=1 to replace it."
elif [[ "$ROLE" == "head" ]]; then
    ray start \
        --head \
        --node-ip-address="$HEAD_IP" \
        --port="$RAY_PORT" \
        --num-cpus="$RAY_CPUS_PER_NODE" \
        --resources="{\"NPU\": $NPU_PER_NODE}" \
        --disable-usage-stats \
        --include-dashboard=false
else
    ray start \
        --address="$HEAD_IP:$RAY_PORT" \
        --node-ip-address="$NODE_IP" \
        --num-cpus="$RAY_CPUS_PER_NODE" \
        --resources="{\"NPU\": $NPU_PER_NODE}" \
        --disable-usage-stats
fi

export RAY_ADDRESS="$HEAD_IP:$RAY_PORT"
python3 -u - "$ROLE" "$NODE_IP" "$CLUSTER_WAIT_SECONDS" <<'CHECK'
import os
import sys
import time

import ray

role, local_ip, timeout = sys.argv[1:]
expected_nodes = int(os.environ["DSV4_NNODES"])
width = int(os.environ["DSV4_NPUS_PER_NODE"])
deadline = time.monotonic() + int(timeout)
ray.init(address=os.environ["RAY_ADDRESS"], logging_level="ERROR")
try:
    while True:
        capacities = {n["NodeManagerAddress"]: n["Resources"].get("NPU", 0)
                      for n in ray.nodes() if n["Alive"]}
        if local_ip in capacities and capacities[local_ip] < width:
            raise SystemExit(f"{local_ip} registered {capacities[local_ip]:g} NPUs in Ray, expected {width}. "
                             "Restart this node's Ray runtime with the requested capacity before training.")
        enough_nodes = sum(count >= width for count in capacities.values()) >= expected_nodes
        if local_ip in capacities and (role == "worker" or enough_nodes):
            print(f"Ray ready for {role}: {capacities}")
            break
        if time.monotonic() >= deadline:
            raise SystemExit(f"Timed out waiting for {local_ip} and the requested topology: {capacities}")
        print(f"Waiting for Ray nodes ({expected_nodes} x {width} NPUs): {capacities}")
        time.sleep(5)
finally:
    ray.shutdown()
CHECK

if [[ "$ROLE" == "head" ]]; then
    echo "Launching Twinkle Server at http://$HEAD_IP:8000"
    exec python3 -m twinkle_server launch --config "$CONFIG_PATH"
fi
