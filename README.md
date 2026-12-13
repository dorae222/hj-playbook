# hj-playbook

[![ci](https://github.com/dorae222/hj-playbook/actions/workflows/ci.yml/badge.svg)](https://github.com/dorae222/hj-playbook/actions/workflows/ci.yml)

[blog.dorae222.com](https://blog.dorae222.com)의 글과 짝을 이루는 학습 저장소다. 글이 설명한 구조를 작은 코드로 직접 만들고, 값을 바꿔 가며 같은 숫자가 나오는지 확인한다. 구현 코드는 패키지나 모듈로, 실험은 노트북으로 나눈다. 글에 나온 숫자는 테스트가 지키므로 `make test`가 통과하면 글의 숫자가 코드에서 그대로 나온다. 모든 코드는 CPU에서 돈다. GPU가 필요한 실험은 실행 기록(`logs/`)만 두고, 테스트와 노트북은 그 기록을 읽는다.

## 목차

- [Quick start](#quick-start)
- [저장소 구조](#저장소-구조)
- [학습 지도](#학습-지도)
- [단계 폴더 하나의 틀](#단계-폴더-하나의-틀)
- [Requirements](#requirements)
- [License](#license)

## Quick start

```bash
make setup                                                           # 모든 의존성 묶음 설치(Python 3.12, CPU용 PyTorch)
make test                                                            # ruff check, ruff format --check, pytest
uv run jupyter lab tracks/01-llm-foundations/00-overview.ipynb       # LLM 부품 여덟 개를 이어 실제 모델에 통과시키는 노트북
uv run jupyter lab projects/mini-serving-engine/00-overview.ipynb    # 서빙 엔진 여섯 단계를 한 번에 비교하는 노트북
```

모든 노트북을 위에서 아래로 다시 실행해 출력까지 저장하려면 `make nb`를 쓴다. 한 폴더만 돌리려면 `make nb P=projects/mini-serving-engine/step03-preemption`처럼 쓴다.

## 저장소 구조

```
hj-playbook/
├── .github/workflows/ci.yml         uv sync → ruff → pytest → 노트북 실행 확인
├── Makefile                         setup, test, lint, fmt, nb
├── pyproject.toml                   의존성 묶음(core와 track별 묶음), pytest, ruff 설정
├── tracks/                          개념을 lesson 단위로 쌓는다. lesson끼리 함수를 가져다 쓴다
│   ├── 01-llm-foundations/          tokenizer에서 학습 한 step까지, 여덟 lesson
│   │   ├── README.md                lesson 표, 실제 모델과 버전
│   │   ├── 00-overview.ipynb        여덟 lesson을 이어 Qwen3-0.6B를 numpy로 통과시킨다
│   │   ├── DEPENDENCIES.md          이 track이 쓰는 묶음과 확인한 버전
│   │   └── 01-tokenizer-bpe/ … 08-training-step/
│   ├── 02-serving-engine/           prefill·decode, paged KV cache, batching, 양자화, metric. 일곱 lesson
│   └── 05-rag/                      BM25에서 GraphRAG까지, 검색·평가 일곱 lesson
└── projects/                        하나의 시스템을 단계별로 키운다
    ├── agent-harness/               agent loop에 검사·승인·메모리·계획·평가를 붙여 가는 여섯 단계
    └── mini-serving-engine/         vLLM 같은 서빙 엔진을 여섯 단계로 키운다
        ├── README.md                구조 그림, 단계 표, vLLM·SGLang 대응 표
        ├── 00-overview.ipynb        같은 요청 묶음을 여섯 단계 엔진에 넣고 비교
        ├── conftest.py              단계마다 자기 폴더의 mini_engine을 import하게 한다
        ├── step01-engine-loop/
        ├── step02-token-budget/
        ├── step03-preemption/
        ├── step04-block-pool/
        ├── step05-prefix-cache/
        └── step06-radix-cache/
```

## 학습 지도

tracks는 개념을 한 lesson씩 쌓고, projects는 시스템 하나를 단계별로 키운다. 권하는 순서는 둘이다. 서빙을 공부한다면 `tracks/01-llm-foundations` → `tracks/02-serving-engine` → `projects/mini-serving-engine`. 응용을 만든다면 `tracks/01-llm-foundations` → `tracks/05-rag` → `projects/agent-harness`.

### tracks/01-llm-foundations

문장 하나가 token이 되어 다음 token을 고르고, 학습이 그 계산을 고치기까지를 여덟 lesson으로 나눈다. lesson마다 numpy 손계산, PyTorch·Hugging Face, 실제 모델(Qwen3-0.6B) 순서로 같은 값을 낸다. 실제 모델 파일이 없으면 그 부분의 테스트와 셀은 건너뛴다(받는 법은 track README에 있다).

| lesson | 배우는 것 | 노트북 |
|---|---|---|
| [01-tokenizer-bpe](tracks/01-llm-foundations/01-tokenizer-bpe/) | BPE merge를 손으로, byte 256개와 정규식 조각으로 실제 tokenizer와 같은 id 내기 | [walkthrough](tracks/01-llm-foundations/01-tokenizer-bpe/walkthrough.ipynb) |
| [02-embedding](tracks/01-llm-foundations/02-embedding/) | embedding은 행 꺼내기, gradient는 나온 행에만, safetensors header 직접 읽기 | [walkthrough](tracks/01-llm-foundations/02-embedding/walkthrough.ipynb) |
| [03-attention](tracks/01-llm-foundations/03-attention/) | Query·Key·Value attention과 causal mask, 실제 head로 확인 | [walkthrough](tracks/01-llm-foundations/03-attention/walkthrough.ipynb) |
| [04-position-rope](tracks/01-llm-foundations/04-position-rope/) | attention이 순서를 모르는 것, RoPE, PI와 YaRN | [walkthrough](tracks/01-llm-foundations/04-position-rope/walkthrough.ipynb) |
| [05-multi-head-gqa](tracks/01-llm-foundations/05-multi-head-gqa/) | head 나누기, GQA, KV cache 크기 | [walkthrough](tracks/01-llm-foundations/05-multi-head-gqa/walkthrough.ipynb) |
| [06-transformer-block](tracks/01-llm-foundations/06-transformer-block/) | RMSNorm, SwiGLU, QK-Norm, decoder layer 하나 | [walkthrough](tracks/01-llm-foundations/06-transformer-block/walkthrough.ipynb) |
| [07-lm-head-sampling](tracks/01-llm-foundations/07-lm-head-sampling/) | LM head, tied weight, temperature·top-k·top-p | [walkthrough](tracks/01-llm-foundations/07-lm-head-sampling/walkthrough.ipynb) |
| [08-training-step](tracks/01-llm-foundations/08-training-step/) | 학습 루프 다섯 줄, 계산 그래프, cross-entropy, AdamW 한 step의 메모리 | [walkthrough](tracks/01-llm-foundations/08-training-step/walkthrough.ipynb) |

짝이 되는 블로그 글은 [track README](tracks/01-llm-foundations/README.md)의 표에 있다.

### tracks/02-serving-engine

서빙 엔진이 요청을 계산하고, KV cache 메모리를 나누고, batch를 짜는 방식을 일곱 lesson으로 나눈다. 글의 작은 예는 CPU 구현으로 다시 계산하고, 24GB GPU 한 장에서 vLLM과 Qwen3-0.6B로 잰 실행 기록은 각 lesson의 `logs/`에 두어 노트북이 다시 읽는다. lesson 표와 짝이 되는 글은 [track README](tracks/02-serving-engine/README.md)에 있다.

| lesson | 배우는 것 |
|---|---|
| [01-prefill-decode](tracks/02-serving-engine/01-prefill-decode/) | prefill과 decode를 FLOP와 byte로 세고, roofline으로 TTFT·TPOT의 하한을 GPU 기록과 견주기 |
| [02-paged-kv-cache](tracks/02-serving-engine/02-paged-kv-cache/) | KV cache를 block으로 나눠 주고 돌려받기, KV 크기가 warmup 뒤 남은 메모리로 정해지는 것 |
| [03-continuous-batching](tracks/02-serving-engine/03-continuous-batching/) | step마다 batch를 다시 짜는 continuous batching과 static·dynamic batching |
| [04-chunked-prefill](tracks/02-serving-engine/04-chunked-prefill/) | 긴 prompt를 budget만큼 잘라 넣고, decode의 멈춤과 TTFT를 맞바꾸는 것 |
| [05-speculative-decoding](tracks/02-serving-engine/05-speculative-decoding/) | 수락 규칙, 기대 token 수, n-gram 추측, spec decode counter 읽기 |
| [06-quantization](tracks/02-serving-engine/06-quantization/) | FP8 변환, group INT4와 AWQ packing, FP8 KV cache가 바꾸는 메모리 |
| [07-vllm-metrics](tracks/02-serving-engine/07-vllm-metrics/) | TTFT·TPOT·ITL·goodput을 내는 규칙, `/metrics` histogram과 분위 보간 |

### tracks/05-rag

질문에 맞는 글을 찾아 prompt에 붙이는 RAG를 일곱 lesson으로 나눈다. 01~04는 순위를 만드는 법, 05는 무엇을 잘라 붙일지, 06은 채점, 07은 답이 여러 곳에 흩어진 질문이다. 자세한 표는 [track README](tracks/05-rag/README.md)에 있다.

| lesson | 배우는 것 |
|---|---|
| [01-bm25](tracks/05-rag/01-bm25/) | BM25가 세는 것(idf × 빈도, k1과 b), TF-IDF와 순위가 갈리는 곳 |
| [02-dense-similarity](tracks/05-rag/02-dense-similarity/) | L2·내적·cosine이 같은 문서를 고르는 조건, 차원 자르기와 int8·binary |
| [03-hybrid-search](tracks/05-rag/03-hybrid-search/) | RRF와 가중 합, alpha와 k 고르기, 후보 수가 정하는 reranker의 상한 |
| [04-reranker](tracks/05-rag/04-reranker/) | bi-encoder와 cross-encoder, reranker가 순위를 내리는 경우 |
| [05-chunking](tracks/05-rag/05-chunking/) | chunk 크기·겹침·제목, top-k와 글자 예산 중 무엇을 맞춰 견줄지 |
| [06-rag-evaluation](tracks/05-rag/06-rag-evaluation/) | 세 축 채점, judge와 보정 |
| [07-graphrag-raptor](tracks/05-rag/07-graphrag-raptor/) | RAPTOR tree와 GraphRAG의 community, map-reduce 답 |

### projects/agent-harness

모델을 부르고, 고른 tool을 돌리고, 결과를 붙여 다시 묻는 agent loop를 여섯 단계로 키운다. 모델 자리에는 대본대로 답하는 가짜 모델을 두어 GPU 없이 같은 결과가 나온다. 단계 표는 [project README](projects/agent-harness/README.md)에 있다.

| 단계 | 배우는 것 |
|---|---|
| [step01-agent-loop](projects/agent-harness/step01-agent-loop/) | loop의 네 부분(호출, 실행, 붙이기, 멈춤), workflow와 agent의 token 차이 |
| [step02-tool-schema](projects/agent-harness/step02-tool-schema/) | tool 정의가 chat template을 거쳐 prompt가 되는 길, 인자 검사와 실행 전 관문 |
| [step03-approval](projects/agent-harness/step03-approval/) | allow·ask·deny 정책, 사람의 승인으로 멈춘 run 이어 가기 |
| [step04-memory](projects/agent-harness/step04-memory/) | 세션 안 목록이 자라는 수, truncation과 compaction, 세션 밖 메모리 |
| [step05-plan-reflect](projects/agent-harness/step05-plan-reflect/) | ReAct와 ReWOO의 token, 다시 계획하기, Reflexion |
| [step06-eval-trace](projects/agent-harness/step06-eval-trace/) | trace를 남기고 그것만 읽어 채점하기, pass^k |

### projects/mini-serving-engine

`projects/mini-serving-engine`은 앞 단계의 코드를 복사해 키운다. 두 단계 폴더를 `diff -r`로 비교하면 그 단계에서 더해진 것만 보인다. 단계마다 블로그 글 한 편과 짝을 이룬다.

| 단계 | 배우는 것 | 노트북 | 짝이 되는 블로그 글 |
|---|---|---|---|
| [step01-engine-loop](projects/mini-serving-engine/step01-engine-loop/) | step 하나가 schedule → execute_model → sample_tokens → update_from_output을 도는 것, token budget 안에서 prompt를 나눠 계산하는 것 | [walkthrough](projects/mini-serving-engine/step01-engine-loop/walkthrough.ipynb) | vLLM에서 요청 하나는 어느 함수들을 지날까? (API server에서 model runner까지) |
| [step02-token-budget](projects/mini-serving-engine/step02-token-budget/) | running 요청에 먼저, waiting 요청에 도착 순서대로 budget을 나누는 것, chunked prefill과 `long_prefill_token_threshold`, `max_num_seqs` | [walkthrough](projects/mini-serving-engine/step02-token-budget/walkthrough.ipynb) | vLLM scheduler는 한 step에 token을 어떻게 나눌까? (scheduler.py의 schedule 읽기) |
| [step03-preemption](projects/mini-serving-engine/step03-preemption/) | KV cache를 block으로 나눠 주는 것, block이 모자라면 running 맨 뒤 요청을 선점하고 다시 계산하는 것 | [walkthrough](projects/mini-serving-engine/step03-preemption/walkthrough.ipynb) | KV cache가 모자라면 scheduler는 누구를 내보낼까? (선점과 재계산) |
| [step04-block-pool](projects/mini-serving-engine/step04-block-pool/) | free block queue, null block, ref_cnt, 돌려받는 순서와 eviction | [walkthrough](projects/mini-serving-engine/step04-block-pool/walkthrough.ipynb) | vLLM은 KV cache block을 어떻게 나눠 주고 돌려받을까? (kv_cache_manager와 block_pool) |
| [step05-prefix-cache](projects/mini-serving-engine/step05-prefix-cache/) | 부모 hash를 넣은 block hash, 앞 block부터 찾다가 멈추는 hit 판정, 마지막 token을 다시 계산하는 까닭 | [walkthrough](projects/mini-serving-engine/step05-prefix-cache/walkthrough.ipynb) | prefix cache hit은 코드에서 어떻게 판정될까? (block hash) |
| [step06-radix-cache](projects/mini-serving-engine/step06-radix-cache/) | radix tree의 match, split, insert, 잠기지 않은 leaf부터 지우는 LRU eviction, page 크기 | [walkthrough](projects/mini-serving-engine/step06-radix-cache/walkthrough.ipynb) | SGLang의 radix tree는 prefix를 어떻게 찾고 지울까? (radix_cache.py 읽기) |

여섯 단계를 한 번에 비교하는 노트북은 [00-overview.ipynb](projects/mini-serving-engine/00-overview.ipynb)다. 구조 그림과 실제 코드 대응 표는 [projects/mini-serving-engine/README.md](projects/mini-serving-engine/README.md)에 있다.

## 단계 폴더 하나의 틀

```
stepNN-<이름>/
├── README.md           배우는 것 / 준비 / 돌리기 / 코드 읽는 순서 / 바꿔 보기 / 예상 결과 / 더 읽기
├── mini_engine/        구현. 파일 하나에 개념 하나, 파일 머리에 짝이 되는 실제 코드와 줄인 것
├── tests/              글의 숫자와 성질을 assert. assert마다 지키는 값을 주석으로 적는다
├── walkthrough.ipynb   패키지를 import해 상태를 표와 그림으로 보여 주는 노트북(실행한 채로 저장)
├── exercises.md        과제 2~3개
└── solutions/          과제의 답과 답을 확인하는 스크립트
```

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- CPU만 쓴다. GPU와 Docker가 필요 없다.
- 실제 모델 가중치는 선택이다. 실제 모델과 맞추는 테스트와 셀만 그 파일을 쓰고, 없으면 건너뛴다.
- GPU 실험(tracks/02-serving-engine 등)은 실행 기록만 저장소에 둔다. 다시 재려면 lesson의 `gpu/` 안내를 따른다.

## License

[MIT](LICENSE)
