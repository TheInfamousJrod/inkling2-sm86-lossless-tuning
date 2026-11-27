#!/usr/bin/env bash
# Example TP2 launcher for thinkingmachines/Inkling-2-Mini (262,144 context) on
# 2x RTX 3090 bridged via NVLink4 (P2P=True).
set -euo pipefail

: "${VLLM_API_KEY:?export VLLM_API_KEY first}"
MODEL_DIR="${MODEL_DIR:-/path/to/models--thinkingmachines--Inkling-2-Mini/snapshots/ed40e7da625f594fc9c4990f5f66be24873c22d7}"
HF_HUB_DIR="${HF_HUB_DIR:-/path/to/huggingface/hub}"
OVERLAY_DIR="${OVERLAY_DIR:-$HOME/.local/share/vllm-inkling2-lossless-opt}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/vllm-inkling2-tp2}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c}"
GPU_SPEC="${GPU_SPEC:-\"device=0,1\"}"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8001}"

mkdir -p "$CACHE_DIR"

exec docker run --rm --name vllm-inkling2-tp2 \
  --gpus "$GPU_SPEC" \
  --ipc=host --network host --shm-size 16g \
  -e VLLM_API_KEY="$VLLM_API_KEY" \
  -e VLLM_TP2_NVLINK="1" \
  -e VLLM_SCONV_TAIL="1" \
  -e VLLM_SKINNY_GEMM="1" \
  -e VLLM_ATTN_RES_2PASS="1" \
  -e VLLM_ATTN_SPLITK="5" \
  -e INKLING2_FAR_ATTN="1" \
  -e VLLM_ATTN_SM86_TUNE="1" \
  -e VLLM_DECODE_SPLIT_MULT="2" \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH="0" \
  -e VLLM_HUMMING_STREAM_K="0" \
  -e VLLM_HUMMING_SM86_TUNE="/usr/local/lib/python3.14/dist-packages/vllm/models/inkling2/nvidia/ops/humming_v3_tp2.json" \
  -e VLLM_MARKOV_FUSED="1" \
  -v "$HF_HUB_DIR:$HF_HUB_DIR:ro" \
  -v "$OVERLAY_DIR:/usr/local/lib/python3.14/dist-packages/vllm" \
  -v "$CACHE_DIR:/root/.cache" \
  "$IMAGE" \
  "$MODEL_DIR" --served-model-name inkling-2-mini-tp2 --host "$HOST" --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 262144 \
  --max-num-seqs 4 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.96 \
  --enable-prefix-caching \
  --compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
  --speculative-config.method=dspark --speculative-config.num_speculative_tokens=7 --speculative-config.draft_sample_method=probabilistic \
  --prefix-cache-retention-interval 64 --enable-batch-sharded-sampling --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling
