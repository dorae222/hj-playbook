# 02-serving-engine: LLM 서빙 엔진의 손잡이 일곱 개

LLM 서빙 엔진(vLLM 같은)이 요청을 어떻게 계산하고, 메모리를 어떻게 나누고, batch를 어떻게 짜는지를 lesson 일곱 개로 나눠 본다. lesson마다 블로그 글 한두 편과 짝을 이룬다. 글의 작은 예는 CPU에서 도는 작은 구현으로 다시 계산하고, 글의 숫자는 테스트가 지킨다. 그 위에 24GB GPU 한 장에서 vLLM 0.34.0과 Qwen3-0.6B로 잰 실행 기록을 `logs/`에 두고, 노트북이 이 기록을 다시 읽는다.

lesson마다 손잡이(설정) 하나를 돌려 무엇이 얼마나 바뀌는지 본다.

- prompt 길이와 TTFT, TPOT
- `gpu_memory_utilization`과 KV block 수
- `max_num_seqs`와 처리량
- `max_num_batched_tokens`와 decode의 멈춤
- n-gram 추측과 TPOT
- FP8 weight, FP8 KV와 KV token 수
- client와 server가 같은 부하를 읽는 법

일곱 lesson의 GPU 기록을 한 표와 그림으로 견주는 노트북은 [00-overview.ipynb](00-overview.ipynb)다.

## lesson

환경의 [CPU]는 CPU만으로 모든 셀이 돈다는 뜻이다. [GPU 24GB]는 `logs/`의 기록을 새로 만들 때 24GB GPU 한 장이 필요하다는 뜻이다. 저장된 기록을 읽는 셀은 CPU에서도 돈다.

| 번호 | 배우는 것 | 노트북 | 짝이 되는 블로그 글 | 환경 |
|---|---|---|---|---|
| [01](01-prefill-decode/) | prefill과 decode가 하는 일을 FLOP와 byte로 세고, roofline으로 TTFT·TPOT의 하한을 내 GPU 기록과 견준다 | [walkthrough](01-prefill-decode/walkthrough.ipynb) | 「첫 token은 왜 느리고 다음 token은 왜 빠를까?」, 「GPU의 무엇이 token 속도를 정할까?」 | [CPU] 기록은 [GPU 24GB] |
| [02](02-paged-kv-cache/) | KV cache를 block으로 나눠 주고 돌려받는 것(block table, null block), KV 크기가 warmup 뒤 남은 메모리로 정해지는 것 | [walkthrough](02-paged-kv-cache/walkthrough.ipynb) | 「KV cache를 block으로 나눠 주면 무엇이 달라질까?」, 「KV cache 크기는 왜 warmup 뒤에 정할까?」 | [CPU] 기록은 [GPU 24GB] |
| [03](03-continuous-batching/) | step마다 batch를 다시 짜는 continuous batching과 static batching, Triton식 dynamic batching의 차이 | [walkthrough](03-continuous-batching/walkthrough.ipynb) | 「batch를 step마다 다시 짜면 누가 덜 기다릴까?」, 「Triton의 dynamic batching은 continuous batching과 무엇이 다를까?」 | [CPU] 기록은 [GPU 24GB] |
| [04](04-chunked-prefill/) | 긴 prompt를 token budget만큼 잘라 넣는 chunked prefill, decode의 멈춤(ITL)과 긴 prompt의 TTFT를 맞바꾸는 것 | [walkthrough](04-chunked-prefill/walkthrough.ipynb) | 「긴 prompt를 잘라 넣으면 decode는 무엇을 얻을까?」, 「P/D 분리는 처리량을 늘리지 않는다: 그럼 언제 쓸까?」 | [CPU] 기록은 [GPU 24GB] |
| [05](05-speculative-decoding/) | 수락 규칙, 기대 token 수, n-gram과 prompt lookup 추측, vLLM의 spec decode counter 읽기 | [walkthrough](05-speculative-decoding/walkthrough.ipynb) | 「speculative decoding을 켜면 큰 모델 한 번에 token이 몇 개 나올까? (vLLM에서 켜고 세기)」, 「모델 없이 추측 디코딩을 할 수 있을까? (n-gram과 prompt lookup)」, 「Speculative Decoding」 | [CPU] 기록은 [GPU 24GB] |
| [06](06-quantization/) | FP8 E4M3 변환, group INT4와 AWQ packing, FP8 KV cache가 메모리와 token 수를 얼마나 바꾸는지 | [walkthrough](06-quantization/walkthrough.ipynb) | 「--quantization awq_marlin을 주면 Marlin kernel로 갈까?」, 「Ampere GPU에서 FP8 KV cache를 켜면 무엇이 달라질까?」 | [CPU] 기록은 [GPU 24GB] |
| [07](07-vllm-metrics/) | chunk 시각에서 TTFT·TPOT·ITL·E2EL·goodput을 내는 규칙, preemption 한 번이 남는 자리, `/metrics` histogram의 차이와 분위 보간 | [walkthrough](07-vllm-metrics/walkthrough.ipynb) | 「preemption 한 번은 benchmark 결과의 어디에 남을까?」, 「성능 지표와 benchmark - TTFT·TPOT·ITL·Goodput」 | [CPU] 기록은 [GPU 24GB] |

글은 [blog.dorae222.com](https://blog.dorae222.com)에 있다. 글과 코드의 숫자가 다르면 글이 기준이다.

lesson 폴더 하나는 같은 틀을 따른다.

```
NN-주제/
├── README.md            배우는 것, 준비, 돌리기, 코드 읽는 순서, 바꿔 보기, 예상 결과, 더 읽기
├── <모듈>.py            글의 구조를 줄인 구현. 머리 docstring에 실제 코드 링크와 줄인 것 목록
├── run.py               argparse로 값을 바꿔 가며 돌리는 진입점
├── test_<모듈>.py       글의 예와 숫자, GPU 기록의 숫자를 지키는 테스트
├── walkthrough.ipynb    개념 → 작은 예 → 단계별 실습 → 정리 → 더 해 볼 것
├── exercises.md         과제
├── solutions/           과제 답(answers.md)과 답을 계산으로 확인하는 check.py
└── logs/                GPU 실행 기록(env.txt, client jsonl, 서버 로그 발췌, /metrics)
```

## 돌리기

이 트랙의 Python 의존성은 저장소의 `core` 묶음과 같다. 판은 [DEPENDENCIES.md](DEPENDENCIES.md)에 있다.

```bash
uv sync                                                    # 저장소 루트에서 한 번
cd tracks/02-serving-engine
uv run pytest                                              # 일곱 lesson의 테스트 182개
uv run ruff check . && uv run ruff format --check .
uv run jupyter lab 00-overview.ipynb                       # 일곱 lesson의 GPU 기록을 견주는 노트북
uv run jupyter nbconvert --to notebook --execute --inplace 03-continuous-batching/walkthrough.ipynb
```

lesson 하나는 그 폴더에서 돌린다. 명령은 lesson의 README "돌리기"에 있다.

```bash
cd 03-continuous-batching
uv run python run.py
uv run python -m solutions.check
```

### GPU 기록을 다시 만들 때

`logs/`의 기록은 아래 환경에서 만들었다.

- GPU: 24GB Ampere GPU 한 장, `gpu_memory_utilization` 0.35 이하
- vLLM 0.34.0. 기록은 `vllm/vllm-openai:v0.34.0`과 같은 vLLM 0.34.0이 든 `vllm/vllm-omni:v0.34.0` 이미지를 entrypoint를 `vllm serve`로 바꿔 띄워 만들었다. 둘 중 어느 이미지를 써도 된다.
- 모델: Qwen/Qwen3-0.6B, revision `c1899de289a04d12100db370d81485cdf75e47ca`
- client: `gpu/client.py`(표준 라이브러리만 쓴다). OpenAI 호환 API로 streaming 요청을 보내고 chunk 도착 시각을 jsonl로 남긴다.

```bash
docker pull vllm/vllm-openai:v0.34.0
huggingface-cli download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
GPU=0 bash gpu/run_lesson.sh 03 ./out                      # lesson 03의 서버 세 개를 차례로 띄우고 지운다
IMAGE=vllm/vllm-omni:v0.34.0 GPU=0 bash gpu/run_lesson.sh 07 ./out
```

`run_lesson.sh`는 설정마다 서버 컨테이너를 띄우고, `/health`가 답하면 client를 돌리고, 로그를 받은 뒤 컨테이너를 지운다. 결과 폴더에는 `*.jsonl`(client 기록), `*.server.log`(서버 로그), `env.txt`(판)가 생긴다. 다 쓴 뒤에는 받은 모델 cache와 결과 폴더를 지운다.
