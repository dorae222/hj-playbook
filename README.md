# hj-playbook

[![ci](https://github.com/dorae222/hj-playbook/actions/workflows/ci.yml/badge.svg)](https://github.com/dorae222/hj-playbook/actions/workflows/ci.yml)

[blog.dorae222.com](https://blog.dorae222.com)의 글과 짝을 이루는 학습 저장소다. 글이 설명한 구조를 작은 코드로 직접 만들고, 값을 바꿔 가며 같은 숫자가 나오는지 확인한다. 구현 코드는 패키지로, 실험은 노트북으로 나눈다. 글에 나온 숫자는 테스트가 지키므로 `make test`가 통과하면 글의 숫자가 코드에서 그대로 나온다. 모든 코드는 CPU에서 돈다.

## 목차

- [Quick start](#quick-start)
- [저장소 구조](#저장소-구조)
- [학습 지도](#학습-지도)
- [단계 폴더 하나의 틀](#단계-폴더-하나의-틀)
- [Requirements](#requirements)
- [License](#license)

## Quick start

```bash
uv sync                                                              # 의존성 설치(Python 3.12, CPU)
make test                                                            # ruff check, ruff format --check, pytest
uv run jupyter lab projects/mini-serving-engine/00-overview.ipynb    # 여섯 단계를 한 번에 비교하는 노트북 열기
```

모든 노트북을 위에서 아래로 다시 실행해 출력까지 저장하려면 `make nb`를 쓴다. 한 폴더만 돌리려면 `make nb P=projects/mini-serving-engine/step03-preemption`처럼 쓴다.

## 저장소 구조

```
hj-playbook/
├── .github/workflows/ci.yml         uv sync → ruff → pytest → 노트북 실행 확인
├── Makefile                         setup, test, lint, fmt, nb
├── pyproject.toml                   의존성 묶음(core), pytest, ruff 설정
└── projects/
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
- CPU만 쓴다. GPU, Docker, 실제 모델 가중치가 필요 없다.

## License

[MIT](LICENSE)
