# 01-llm-foundations 의존성

이 track은 저장소 기본 묶음(core)에 더해 PyTorch와 Hugging Face 라이브러리를 쓴다. 루트의 `pyproject.toml`과 `uv.lock`은 이 track에서 고치지 않았다. 아래 묶음을 루트에 더하는 것은 따로 정한다.

## 묶음 이름: `llm-foundations`

루트 `pyproject.toml`의 `[dependency-groups]`에 더할 내용이다. 버전은 이 track의 테스트 164개와 노트북 9개를 돌린 환경 그대로다.

```toml
[dependency-groups]
llm-foundations = [
    "torch==2.15.0",
    "transformers==5.27.1",
    "tokenizers==0.23.3",
    "safetensors==0.8.0",
    "huggingface_hub==2.7.0",
    "regex==2026.12.10",
]
```

| 패키지 | 버전 | 쓰는 곳 |
|---|---|---|
| torch | 2.15.0 | 02~08의 라이브러리 비교(02는 `nn.Embedding`), 08의 학습 루프와 autograd |
| transformers | 5.27.1 | 실제 모델(Qwen3-0.6B, GPT-2) 불러오기, logits warper(07), loss(08). 코드 링크의 commit `aa0bd03`과 같은 버전 |
| tokenizers | 0.23.3 | 01의 BpeTrainer 비교(노트북)와 tokenizer.json 읽기(테스트) |
| safetensors | 0.8.0 | 02의 손으로 쓴 reader와 라이브러리 비교, `real_model.load_tensor` |
| huggingface_hub | 2.7.0 | 모델 파일 찾기와 받기(`real_model.py --download`) |
| regex | 2026.12.10 | 01의 GPT-2·Qwen 정규식(`\p{L}` 같은 Unicode 분류) |

## 같이 쓰는 core 묶음(고치지 않음)

core는 버전 하한만 적혀 있다. 이 track을 확인한 버전은 이렇다.

| 패키지 | 버전 |
|---|---|
| Python | 3.12.10 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |
| pytest | 9.2.0 |
| jupyter | 1.1.1 |
| jupyterlab | 4.6.7 |
| nbconvert | 7.18.0 |
| nbformat | 5.11.1 |
| ipykernel | 7.4.0 |
| ruff | 0.17.7 |

pandas는 core에 있지만 이 track은 쓰지 않는다.

## GPU 기록의 환경

`08-training-step/logs/2026-12-13-qwen3-train-step-gpu.log`는 위 환경이 아니라 GPU용 container에서 `real_step.py`를 돌린 결과다. 그 기록의 첫 줄에 환경이 적혀 있다.

| 항목 | 값 |
|---|---|
| 장치 | 24GB GPU 한 장 |
| Python | 3.12.3 |
| torch | 2.14.0+cu130 |
| transformers | 5.22.0 |
| numpy | 2.2.6 |

`real_step.py`는 transformers 5.22.0과 5.27.1에서 같은 코드로 돈다(Qwen3 구조와 `labels` loss가 같다). CPU의 작은 Qwen3 실행은 위의 `llm-foundations` 환경에서 테스트가 지킨다.

## 루트에 더할 때 함께 볼 것

- pytest: 루트의 `testpaths = ["projects"]`라 `uv run pytest`만으로는 이 track이 돌지 않는다. `testpaths`에 `"tracks"`를 더하거나 `uv run pytest tracks/01-llm-foundations`로 경로를 준다. track의 `conftest.py`가 import 경로를 정하므로 `--import-mode=importlib`와 함께 돈다.
- CI: 모델 파일이 없으면 실제 모델을 쓰는 테스트 38개를 건너뛰고 126개가 돈다. 노트북 실행(`make nb`)은 모델 파일이 없어도 "건너뜀"을 찍고 끝난다. 모델까지 확인하려면 CI에서 `real_model.py --download`(약 2.1GB)를 먼저 돌린다.
- torch 크기: Linux의 기본 torch wheel은 CUDA 라이브러리를 함께 받는다. CPU만 쓰는 CI에서는 `[tool.uv.sources]`에 PyTorch CPU index(`https://download.pytorch.org/whl/cpu`)를 지정하면 받는 양이 크게 준다.
- `uv.lock`: 묶음을 더한 뒤 `uv lock`으로 다시 만든다.
