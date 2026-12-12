#!/usr/bin/env bash
# lesson 하나의 GPU 실험을 돈다: vLLM 서버 컨테이너를 설정마다 띄우고, 그 안에서 client.py를 돌리고, 지운다.
#
# 쓰는 법:  GPU=0 bash gpu/run_lesson.sh 01 ./out
#   첫 인자: lesson 번호(01~07). 둘째 인자: 결과를 쓸 폴더(없으면 만든다).
#   GPU: 쓸 GPU 번호(docker --gpus device=$GPU). 다른 작업과 GPU를 나눠 쓰면 비어 있는 번호를 준다.
#   IMAGE: vLLM 이미지. 기본은 vllm/vllm-openai:v0.34.0. 같은 vLLM 판이 든 다른 이미지도 된다.
#   MODEL_DIR: Hugging Face cache 안의 Qwen3-0.6B 폴더(models--Qwen--Qwen3-0.6B). 읽기 전용으로 붙인다.
#
# 미리 받아 둘 것: docker pull vllm/vllm-openai:v0.34.0
#                  huggingface-cli download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
# 결과 폴더에는 실험마다 *.jsonl(client 기록), *.server.log(서버 로그), env.txt(버전)가 생긴다.
# 컨테이너는 실험마다 지운다(--rm 대신 docker rm -f: 로그를 먼저 받아야 하므로).
set -euo pipefail

LESSON="$1"
OUT="$2"
GPU="${GPU:-0}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.34.0}"
MODEL_DIR="${MODEL_DIR:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B}"
# 모델 판을 고정한다. Hugging Face Qwen/Qwen3-0.6B의 commit.
REVISION=c1899de289a04d12100db370d81485cdf75e47ca
HERE="$(cd "$(dirname "$0")" && pwd)"
NAME="se-vllm-$LESSON"
mkdir -p "$OUT"

# 서버를 띄우고 /health가 답할 때까지 기다린다. 첫 인자는 실험 이름, 나머지는 vllm serve 인자.
start_server() {
  local tag="$1"
  shift
  docker run -d --name "$NAME" --gpus "device=$GPU" --shm-size 4g \
    -v "$MODEL_DIR":/models/qwen3-0.6b:ro -v "$HERE":/gpu:ro \
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    --entrypoint vllm "$IMAGE" serve "/models/qwen3-0.6b/snapshots/$REVISION" \
    --served-model-name qwen3-0.6b --max-model-len 8192 --seed 0 "$@" >/dev/null
  echo "$(date +%T) $tag: 서버 시작 $*"
  # 모델이 작아도 torch.compile과 CUDA graph 준비에 1~2분이 걸린다. 10분 안에 답이 없으면 실패로 본다.
  for _ in $(seq 1 120); do
    if docker exec "$NAME" python3 -c \
      "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null; then
      echo "$(date +%T) $tag: 준비됨"
      return 0
    fi
    if [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" != "true" ]; then
      echo "$(date +%T) $tag: 서버가 시작 중에 끝남"
      return 1
    fi
    sleep 5
  done
  return 1
}

# 서버 로그를 남기고 컨테이너를 지운다.
stop_server() {
  local tag="$1"
  docker logs "$NAME" >"$OUT/$tag.server.log" 2>&1 || true
  docker rm -f "$NAME" >/dev/null
  echo "$(date +%T) $tag: 서버 지움"
}

# client.py를 서버 컨테이너 안에서 돈다(서버와 같은 network라 포트를 밖으로 내지 않는다).
client() {
  docker exec "$NAME" python3 /gpu/client.py "$@"
}

# 버전 기록: 이미지 안의 Python, vLLM, torch와 GPU 종류·드라이버.
record_env() {
  {
    echo "date: $(date -u +%F)"
    echo "os: $(uname -sm)"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i "$GPU"
    docker run --rm --entrypoint python3 "$IMAGE" -c \
      "import sys, vllm, torch, transformers; print('python', sys.version.split()[0]); print('vllm', vllm.__version__); print('torch', torch.__version__); print('transformers', transformers.__version__)"
  } >"$OUT/env.txt" 2>&1
}

# lesson 01: prompt 길이마다 TTFT와 TPOT. prefix cache를 꺼 같은 prompt가 재사용되지 않게 한다.
lesson_01() {
  start_server l01 --gpu-memory-utilization 0.35 --no-enable-prefix-caching
  client latency --prompt-lens 16 128 512 1024 2048 4096 7936 --max-tokens 128 --repeats 3 >"$OUT/l01-latency.jsonl"
  stop_server l01
}

# lesson 02: gpu_memory_utilization만 바꿔 서버가 잡는 KV cache token 수를 본다.
lesson_02() {
  for u in 0.25 0.30 0.35; do
    start_server "l02-u$u" --gpu-memory-utilization "$u"
    client metrics >"$OUT/l02-u$u.metrics.txt"
    stop_server "l02-u$u"
  done
}

# lesson 03: max_num_seqs(한 step에 함께 도는 요청 수의 상한)를 바꿔 같은 요청 64개를 보낸다.
lesson_03() {
  for s in 1 8 64; do
    start_server "l03-seqs$s" --gpu-memory-utilization 0.35 --max-num-seqs "$s" --no-enable-prefix-caching
    client load --num-requests 64 --concurrency 64 --prompt-len 256 --max-tokens 128 >"$OUT/l03-seqs$s.jsonl"
    stop_server "l03-seqs$s"
  done
}

# lesson 04: token budget(max_num_batched_tokens)을 바꿔 긴 prompt가 decode를 얼마나 멈추게 하는지 본다.
lesson_04() {
  for b in 512 8192; do
    start_server "l04-budget$b" --gpu-memory-utilization 0.35 --max-num-batched-tokens "$b" --no-enable-prefix-caching
    client interference --long-len 7680 --num-long 3 --decode-tokens 600 >"$OUT/l04-budget$b.jsonl"
    stop_server "l04-budget$b"
  done
}

# lesson 05: n-gram speculative decoding을 켜고 끈다(글과 같은 설정: draft 3개, n-gram 2~4). 베끼기 좋은 prompt와 아닌 prompt를 차례로 넣는다.
lesson_05() {
  local spec='{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":4}'
  for cfg in base ngram; do
    if [ "$cfg" = ngram ]; then
      start_server "l05-$cfg" --gpu-memory-utilization 0.35 --no-enable-prefix-caching --speculative-config "$spec"
    else
      start_server "l05-$cfg" --gpu-memory-utilization 0.35 --no-enable-prefix-caching
    fi
    client text --prompt-file /gpu/prompts/copy_code.txt --name copy --max-tokens 256 --repeats 3 --ignore-eos >"$OUT/l05-$cfg.jsonl"
    client metrics >"$OUT/l05-$cfg.after-copy.metrics.txt"
    client text --prompt-file /gpu/prompts/free_story.txt --name free --max-tokens 256 --repeats 3 --ignore-eos >>"$OUT/l05-$cfg.jsonl"
    client metrics >"$OUT/l05-$cfg.after-free.metrics.txt"
    stop_server "l05-$cfg"
  done
}

# lesson 06: BF16, weight FP8, KV cache FP8를 비교한다. 서버가 뜨지 않는 설정도 그 로그를 남긴다.
lesson_06() {
  local cfg
  for cfg in bf16 fp8 kvfp8; do
    local extra=()
    [ "$cfg" = fp8 ] && extra=(--quantization fp8)
    [ "$cfg" = kvfp8 ] && extra=(--kv-cache-dtype fp8)
    if start_server "l06-$cfg" --gpu-memory-utilization 0.35 --no-enable-prefix-caching "${extra[@]}"; then
      client text --prompt-file /gpu/prompts/quant_check.txt --name quant --max-tokens 64 --repeats 3 >"$OUT/l06-$cfg.jsonl"
      client load --num-requests 64 --concurrency 32 --prompt-len 512 --max-tokens 128 >>"$OUT/l06-$cfg.jsonl"
    fi
    stop_server "l06-$cfg"
  done
}

# lesson 07: 부하 앞뒤로 /metrics를 긁어 두 번의 차이로 이번 부하의 분포를 읽는다.
lesson_07() {
  start_server l07 --gpu-memory-utilization 0.35 --no-enable-prefix-caching
  client metrics >"$OUT/l07-before.metrics.txt"
  client load --num-requests 32 --concurrency 8 --prompt-len 512 --max-tokens 64 >"$OUT/l07-load.jsonl"
  client metrics >"$OUT/l07-after.metrics.txt"
  stop_server l07
}

# 중간에 실패해도 컨테이너를 남기지 않는다. 남아 있으면 로그를 먼저 받는다.
cleanup() {
  if docker inspect "$NAME" >/dev/null 2>&1; then
    docker logs "$NAME" >"$OUT/failed.server.log" 2>&1 || true
    docker rm -f "$NAME" >/dev/null
  fi
}
trap cleanup EXIT
# 앞 실험이 남긴 같은 이름의 컨테이너가 있으면 지운다(이 스크립트가 만든 이름만).
docker rm -f "$NAME" >/dev/null 2>&1 || true
record_env
"lesson_$LESSON"
