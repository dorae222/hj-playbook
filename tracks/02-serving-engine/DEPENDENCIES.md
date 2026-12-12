# 02-serving-engine 의존성

이 트랙의 의존성 묶음 이름은 `serving-engine`이다. CPU에서 도는 코드, 테스트, 노트북이 쓰는 패키지는 저장소 `pyproject.toml`의 `core` 묶음에 모두 들어 있다. 그래서 `uv sync`만으로 이 트랙이 돈다. 아래 판은 이 트랙의 테스트와 노트북을 모두 돌려 확인한 판이다.

## Python 묶음 `serving-engine` (CPU)

Python 3.12.10에서 확인했다.

| 패키지 | 판 | 쓰는 곳 |
|---|---|---|
| numpy | 2.5.5 | 모든 lesson의 구현과 노트북 |
| pandas | 3.1.2 | 노트북의 표, GPU 기록(jsonl) 읽기 |
| matplotlib | 3.11.2 | 노트북의 그림 |
| pytest | 9.2.0 | `test_*.py` |
| jupyter | 1.1.1 | 노트북 열기 |
| jupyterlab | 4.6.7 | 노트북 열기 |
| nbconvert | 7.18.0 | 노트북을 위에서 아래로 다시 실행 |
| nbformat | 5.11.1 | nbconvert가 쓴다 |
| nbclient | 0.11.0 | nbconvert가 쓴다 |
| ipykernel | 7.4.0 | 노트북 kernel |
| ruff | 0.17.7 | `ruff check`, `ruff format` |

저장소의 묶음으로 옮길 때는 이렇게 쓴다.

```toml
[dependency-groups]
serving-engine = [
    "numpy==2.5.5",
    "pandas==3.1.2",
    "matplotlib==3.11.2",
    "pytest==9.2.0",
    "jupyter==1.1.1",
    "jupyterlab==4.6.7",
    "nbconvert==7.18.0",
    "nbformat==5.11.1",
    "nbclient==0.11.0",
    "ipykernel==7.4.0",
    "ruff==0.17.7",
]
```

그 밖의 import는 표준 라이브러리다(argparse, dataclasses, json, math, re, statistics 등). `gpu/client.py`는 표준 라이브러리만 써서(http.client, threading, concurrent.futures) GPU 서버 쪽에 따로 설치할 것이 없다.

## GPU 기록을 만든 환경

`logs/`의 기록을 다시 만들 때만 필요하다. 모든 lesson의 `logs/env.txt`에 같은 내용이 있다.

| 항목 | 판 |
|---|---|
| GPU | 24GB Ampere GPU 한 장, `gpu_memory_utilization` 0.35 이하 |
| vLLM | 0.34.0 |
| docker 이미지 | `vllm/vllm-omni:v0.34.0`(`vllm/vllm-openai:v0.34.0`과 같은 vLLM 0.34.0이 든 이미지, entrypoint를 `vllm serve`로 바꿔 띄움) |
| 이미지 안의 Python | 3.12.3 |
| torch | 2.14.0+cu130 |
| transformers | 5.22.0 |
| 모델 | Qwen/Qwen3-0.6B, revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| 실행 날짜 | 2026-12-12 (UTC) |

## 남은 일

- 저장소 `pyproject.toml`에 `serving-engine` 묶음을 더하는 일. 이 트랙의 작업은 저장소 루트 파일을 바꾸지 않는다.
- 저장소의 `pytest` 설정(`testpaths`)과 CI는 아직 이 트랙을 돌지 않는다. 지금은 `tracks/02-serving-engine` 안에서 `uv run pytest`로 돌린다.
