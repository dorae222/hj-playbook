# 02. PagedAttention: KV cache를 block으로 나눠 주고, 크기는 warmup 뒤에 정한다

## 배우는 것
- token 하나의 KV cache는 2 × layer × KV head × head_dim × dtype byte라는 것. Qwen3-0.6B는 114,688 byte, Qwen2.5-0.5B는 12,288 byte다.
- PagedAttention의 block 관리: 빈 block의 줄(free queue) 앞에서 block을 꺼내 주고, 끝난 요청의 block은 맨 뒤 block부터 줄 앞에 돌려 세운다. 0번은 null block이라 주지 않는다. block table과 slot 번호(block 번호 × block_size + 칸)를 계산한다.
- 글의 요청 넷에서 요청마다 최대 길이를 잡는 방식은 54.7%, block 방식은 82.0%가 찬다. 빈칸은 요청마다 마지막 block 안에만 남는다.
- block이 모두 몇 개인지는 기동 때 warmup 뒤에 정한다. CPU 글의 예는 예산 3.40 GiB에서 엔진이 쓰는 2.78 GiB를 빼고 남은 0.62 GiB가 54,144 token이 된다.
- 24GB GPU 한 장에서 vLLM 0.34.0은 warmup 전 추정(6.37 GiB)이 아니라, CUDA graph까지 잡은 뒤 다시 재서 856 block(5.85 GiB, 54,784 token)을 붙였다.

## 준비
- 앞 lesson: 01(prefill과 decode, KV cache가 token마다 는다는 것).
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다. 노트북의 Step 6은 저장된 GPU 기록(`logs/`)을 읽기만 한다. 기록을 새로 만들려면 [GPU 24GB]와 `../gpu/run_lesson.sh`가 필요하다.
- 파일
  - `paged_kv.py`: token 하나의 KV byte(`kv_bytes_per_token`), block 줄(`BlockPool`), 요청별 block table과 slot(`KVCacheManager`), 글의 요청 넷과 순서(`REQUESTS`, `SCHEDULE`, `replay`), 찬 비율(`fill_ratio`), 기동 때의 크기 계산(`kv_cache_tokens`, `blocks_to_tokens_gib`).
  - `run.py`: block 재현을 step마다 출력하고, 손잡이를 주면 KV cache 크기를 센다.
  - `test_paged_kv.py`: 글의 숫자와 GPU 기동 로그의 숫자를 지키는 테스트.
  - `walkthrough.ipynb`: 작은 예부터 GPU 기록까지 따라가는 노트북.
  - `exercises.md`, `solutions/`: 과제와 답, 답을 확인하는 코드.
  - `logs/`: GPU 실행 기록. `env.txt`(실행 환경), `l02-u{0.25,0.30,0.35}.server-excerpt.log`(서버 시작 로그의 요점), `l02-u*.metrics.txt`(`/metrics` 전체).

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/02-serving-engine/02-paged-kv-cache
uv run python run.py                          # 글의 예: block 12개, block 하나에 token 4개
uv run python run.py --block-size 2 --num-blocks 24
uv run python run.py --layers 24 --kv-heads 2 --head-dim 64 --kv-gib 0.62 --unit 128     # CPU 글의 예
uv run python run.py --layers 28 --kv-heads 8 --head-dim 128 --gpu-blocks 856 --unit 64  # GPU 기록
uv run pytest                                 # 글과 기록의 숫자를 지키는 테스트
uv run python -m solutions.check              # 과제 답 확인
uv run jupyter lab walkthrough.ipynb
```

GPU 기록을 다시 만들 때(24GB GPU 한 장, vLLM 0.34.0 이미지와 Qwen3-0.6B를 미리 받아 둔다):

```bash
GPU=0 bash ../gpu/run_lesson.sh 02 ./out      # util 0.25, 0.30, 0.35로 한 번씩 띄워 기동 로그와 /metrics를 남긴다
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `paged_kv.py` `kv_bytes_per_token` | 2(K, V) × layer × KV head × head_dim × dtype byte |
| 2 | `paged_kv.py` `BlockPool` | 0번을 null block으로 떼는 곳, `get_new_blocks`는 줄 앞에서, `free_blocks`는 받은 순서 그대로 줄 앞에 |
| 3 | `paged_kv.py` `KVCacheManager.allocate`, `free` | 모자란 만큼만 block을 받는 `cdiv`, 맨 뒤 block부터 넘기는 `reversed` |
| 4 | `paged_kv.py` `KVCacheManager.slot_mapping` | slot = block_table[pos // bs] × bs + pos % bs |
| 5 | `paged_kv.py` `SCHEDULE`, `replay` | step마다 계산할 token을 먼저 자리 잡고, 끝난 요청이 block을 돌려주는 순서 |
| 6 | `paged_kv.py` `fill_ratio` | 연속 방식은 요청마다 12칸, block 방식은 block 수 × 4칸 |
| 7 | `paged_kv.py` `kv_cache_tokens`, `blocks_to_tokens_gib` | 남은 byte를 block 단위로 내리는 계산과, 로그의 block 수를 token·GiB로 바꾸는 계산 |
| 8 | `run.py` `main` | 손잡이(`--num-blocks`, `--block-size`, `--layers`, `--kv-gib`, `--gpu-blocks`, `--unit`) |

## 바꿔 보기
1. `--num-blocks 8`로 돌리면 step 5에서 멈춘다. 오류가 나는 곳을 보고, 실제 스케줄러라면 이 전에 무엇을 했을지(lesson 07의 preemption) 생각한다.
2. `--block-size`를 1, 2, 8로 바꿔 마지막 줄의 찬 비율과 block table의 길이가 어떻게 맞바뀌는지 본다(block 수는 넉넉히 `--num-blocks 64`).
3. `--gpu-blocks`를 512, 688로 바꿔 util 0.25, 0.30의 기동 로그(32,768, 44,032 token)와 같은지 본다.

## 예상 결과
`uv run python run.py`의 출력(앞 두 step과 끝).

```
step 1
  A: token  6개  block table [1, 2]  <- 새 block [1, 2]
  B: token  2개  block table [3]  <- 새 block [3]
  free queue: [4, 5, 6, 7, 8, 9, 10, 11]
step 2
  A: token  7개  block table [1, 2]
  B: token  3개  block table [3]
  C: token  6개  block table [4, 5]  <- 새 block [4, 5]
  free queue: [6, 7, 8, 9, 10, 11]
...
step 6
  A: token 11개  block table [1, 2, 3]
  D: token  6개  block table [6, 8]
  끝난 요청: A D
  free queue: [8, 6, 3, 2, 1, 7, 5, 4, 9, 10, 11]
찬 비율: 연속(12 token씩) 54.7%, block 82.0%
```

- step 4에 A는 B가 돌려준 3번을 받는다. 돌려받은 block이 줄 맨 앞에 서기 때문이다. 다 끝난 뒤 prompt 10 token인 요청 E는 [8, 6, 3]을 받고 slot mapping은 [32, 33, 34, 35, 24, 25, 26, 27, 12, 13]이다.
- GPU 기록(24GB GPU 한 장, vLLM 0.34.0, Qwen3-0.6B, block_size 64):

| util | 예산 | warmup 전 추정 | 실제 KV cache | token | 8,192 token 요청 |
|---|---|---|---|---|---|
| 0.25 | 5.89 GiB | 4.02 GiB | 512 block, 3.50 GiB | 32,768 | 4.00개 |
| 0.30 | 7.07 GiB | 5.19 GiB | 688 block, 4.70 GiB | 44,032 | 5.38개 |
| 0.35 | 8.25 GiB | 6.37 GiB | 856 block, 5.85 GiB | 54,784 | 6.69개 |

- warmup 뒤 엔진이 쓰는 메모리는 세 경우 모두 2.23 GiB였다. 예산이 늘면 KV cache만 는다.
- `uv run pytest`는 이 폴더의 테스트 23개가 모두 통과한다.

GPU 기록은 측정 환경 하나의 값이다. 같은 급의 GPU라도 driver, vLLM 판, attention backend에 따라 엔진이 쓰는 몫이 달라 block 수가 바뀐다.

## 더 읽기
- 블로그 글: 「KV cache를 block으로 나눠 주면 무엇이 달라질까?」, 「KV cache 크기는 왜 warmup 뒤에 정할까?」, 앞 글 「KV cache는 메모리를 얼마나 쓸까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Kwon 외, "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023. https://arxiv.org/abs/2309.06180
- vLLM 코드(v0.34.0)
  - block 줄과 null block: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/block_pool.py
  - free queue와 KV cache 크기 로그: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_utils.py
  - 요청별 block 할당과 반환: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/single_type_kv_cache_manager.py
- Qwen3-0.6B config: https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json
