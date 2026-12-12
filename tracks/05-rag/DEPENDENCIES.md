# 05-rag 의존성

이 트랙은 저장소 기본 묶음(core)에 더해 PyTorch, Hugging Face, sentence-transformers, scikit-learn, Leiden과 token 수 세기 라이브러리를 쓴다. 루트의 `pyproject.toml`과 `uv.lock`은 이 트랙에서 고치지 않았다. 아래 묶음을 루트에 더하는 것은 따로 정한다.

## 묶음 이름: `rag`

루트 `pyproject.toml`의 `[dependency-groups]`에 더할 내용이다. 버전은 이 트랙의 테스트 189개와 노트북 8개를 돌린 환경 그대로다.

```toml
[dependency-groups]
rag = [
    "torch==2.15.0",
    "transformers==5.27.1",
    "sentence-transformers==6.3.0",
    "huggingface_hub==2.7.0",
    "scikit-learn==1.10.0",
    "graspologic-native==1.3.1",
    "tiktoken==0.14.0",
]
```

| 패키지 | 버전 | 쓰는 곳 |
|---|---|---|
| torch | 2.15.0 | 04의 InfoNCE 학습(`contrastive_toy.py`), 02·04 노트북, sentence-transformers의 계산 |
| transformers | 5.27.1 | 02·04의 `gpu/` 스크립트(Qwen3-Embedding, Qwen3-Reranker), 노트북의 로그 끄기 |
| sentence-transformers | 6.3.0 | bge-small 벡터(`shared/encoders.py`), MiniLM cross-encoder(04), all-mpnet-base-v2(07) |
| huggingface_hub | 2.7.0 | 모델 받기, 노트북의 진행 막대 끄기 |
| scikit-learn | 1.10.0 | 06의 judge(logistic regression), 07의 RAPTOR 묶음(Gaussian Mixture) |
| graspologic-native | 1.3.1 | 07의 Leiden community(`hierarchical_leiden`, microsoft/graphrag와 같은 함수) |
| tiktoken | 0.14.0 | 07의 token 수(`cl100k_base`, microsoft/graphrag의 기본 encoding) |

위 패키지가 함께 설치하는 것 가운데 이 트랙에서 확인한 버전은 tokenizers 0.23.3, safetensors 0.8.0, scipy 1.18.1, networkx 3.7이다. 이 트랙의 코드는 이들을 직접 import하지 않는다.

## 같이 쓰는 core 묶음(고치지 않음)

core는 버전 하한만 적혀 있다. 이 트랙을 확인한 버전은 이렇다.

| 패키지 | 버전 |
|---|---|
| Python | 3.12.10 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| pytest | 9.2.0 |
| jupyter | 1.1.1 |
| jupyterlab | 4.6.7 |
| nbconvert | 7.18.0 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| ipykernel | 7.4.0 |
| ruff | 0.17.7 |

## GPU 기록의 환경

`02-dense-similarity/logs/2026-12-12-qwen3-embedding-mrl.log`와 `04-reranker/logs/2026-12-12-qwen3-reranker.log`는 위 환경이 아니라 GPU용 container에서 `gpu/` 스크립트를 돌린 결과다. 기록의 첫 줄에 환경이 적혀 있다.

| 항목 | 값 |
|---|---|
| 장치 | 24GB GPU 한 장 |
| torch | 2.14.0+cu130 |
| transformers | 5.22.2 |
| 정밀도 | bfloat16 |

두 스크립트는 transformers 5.22.2와 5.27.1에서 같은 코드로 돈다(`AutoModel`, `AutoModelForCausalLM`과 `dtype` 인자). 결과 숫자는 `results/qwen3_*.csv`로 옮겨 두었고, 테스트와 노트북은 이 CSV를 읽는다.

## 루트에 더할 때 함께 볼 것

- pytest: 루트의 `testpaths = ["projects"]`라 `uv run pytest`만으로는 이 트랙이 돌지 않는다. `testpaths`에 `"tracks"`를 더하거나 `uv run pytest tracks/05-rag`로 경로를 준다. 트랙의 `conftest.py`가 import 경로를 정하므로 `--import-mode=importlib`와 함께 돈다.
- CI: 테스트 189개는 lesson의 `results/*.csv`와 글의 숫자만 쓰므로 데이터와 모델 없이 돈다(빈 데이터 폴더와 빈 Hugging Face 캐시로 확인). 노트북 실행(`make nb P=tracks/05-rag`)은 SciFact(3.1MB)와 모델 셋(bge-small 약 130MB, MiniLM 약 90MB, all-mpnet-base-v2 약 420MB)을 받고 벡터와 점수를 `.data/cache/`에 만든다. 캐시가 없으면 04의 MiniLM 점수만으로 CPU에서 8분쯤 걸린다. CI에서는 00-overview만 돌리거나 `.data/cache/`를 캐시해 두는 편이 낫다.
- torch 크기: Linux의 기본 torch wheel은 CUDA 라이브러리를 함께 받는다. CPU만 쓰는 CI에서는 `[tool.uv.sources]`에 PyTorch CPU index(`https://download.pytorch.org/whl/cpu`)를 지정하면 받는 양이 크게 준다.
- `uv.lock`: 묶음을 더한 뒤 `uv lock`으로 다시 만든다.
