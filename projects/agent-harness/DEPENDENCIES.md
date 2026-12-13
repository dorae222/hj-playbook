# agent-harness 의존성

이 프로젝트의 코드(`mini_agent`)는 Python 표준 라이브러리만 쓴다. 테스트와 노트북은 저장소 기본 묶음(core)만으로 돈다. 아래 묶음은 세 가지 선택 작업에만 필요하다. 루트의 `pyproject.toml`, `uv.lock`, `Makefile`은 이 프로젝트에서 고치지 않았다. 묶음을 루트에 더하는 것은 따로 정한다.

## 묶음 이름: `agent-harness`

루트 `pyproject.toml`에 들어간 버전이다. 다른 묶음과 함께 설치하려고 transformers, tokenizers, tiktoken을 저장소 전체와 같은 버전으로 맞췄고, 선택 테스트 10개를 포함해 이 버전에서 모두 통과한다.

```toml
[dependency-groups]
agent-harness = [
    "openai==3.68.0",
    "transformers==5.27.1",
    "tokenizers==0.23.3",
    "jinja2==3.1.6",
    "tiktoken==0.14.0",
]
```

| 패키지 | 버전 | 쓰는 곳 |
|---|---|---|
| openai | 3.68.0 | step06의 실제 모델 모드(`python -m mini_agent served`). OpenAI 호환 서버(vLLM 등)에 Chat Completions로 묻는다 |
| transformers | 5.27.1 | step02~06의 `tests/test_tokenizer_optional.py`. 손으로 옮긴 Qwen3 chat template이 `apply_chat_template`과 글자까지 같은지 본다 |
| tokenizers | 0.23.3 | 같은 선택 테스트, 그리고 `tools/measure_tokens.py`의 Qwen3 token 세기 |
| jinja2 | 3.1.6 | transformers가 chat template(Jinja)을 렌더할 때 쓴다 |
| tiktoken | 0.14.0 | `tools/measure_tokens.py`의 o200k_base token 세기(step05의 짝 글이 쓴 tokenizer) |

묶음 없이 한 번만 쓸 때는 `uv run --with`로 그 자리에서 더한다.

```bash
cd projects/agent-harness

# 1. 실제 모델 모드(step06). 서버가 tool call parser를 켜고 떠 있어야 한다.
cd step06-eval-trace
uv run --with openai==3.68.0 python -m mini_agent served \
  --base-url http://localhost:8000/v1 --model Qwen/Qwen3-0.6B --trials 8 --out /tmp/served.jsonl
cd ..

# 2. 선택 테스트: template과 token 표를 실제 tokenizer와 견준다.
#    QWEN3_TOKENIZER에는 Qwen3의 tokenizer.json과 tokenizer_config.json이 든 폴더를 준다.
QWEN3_TOKENIZER=~/work/qwen3 uv run --with transformers==5.27.1 --with tokenizers==0.23.3 \
  --with jinja2==3.1.6 pytest step0*/tests/test_tokenizer_optional.py
```

## token 표 다시 재기

테스트와 노트북은 tokenizer 없이 돈다. prompt 글자마다 미리 잰 token 수를 `data/tokens.json`에서 찾는다(글자의 sha256 앞 16자가 열쇠). 글자를 바꾸면 표에 없는 글자가 생겨 테스트가 `MissingTokenCount`로 멈춘다. 그때는 아래 두 단계로 표를 채운다. 자세한 것은 `tools/measure_tokens.py`의 docstring에 있다.

```bash
cd projects/agent-harness
# 1. 기록 모드로 테스트를 돌려 표에 없는 글자를 모은다(그동안 그 글자의 수는 0으로 센다).
AH_RECORD_TOKENS=/tmp/new.jsonl uv run pytest
# 2. 모은 글자를 재서 표에 넣는다.
uv run --with tokenizers==0.23.3 --with tiktoken==0.14.0 python tools/measure_tokens.py \
  --qwen3-tokenizer ~/work/qwen3/tokenizer.json --add /tmp/new.jsonl
```

| 표의 구역 | tokenizer | 쓰는 단계 |
|---|---|---|
| `qwen3` | Hugging Face Qwen/Qwen3-8B의 tokenizer.json(Qwen3-0.6B와 어휘가 같다) | step02~04, step06 |
| `o200k_base` | tiktoken 0.14.0 | step05 |

step01은 표를 쓰지 않는다. 짝 글이 정한 가정 값(system과 tool 설명 400 같은)을 상수로 둔다.

## 같이 쓰는 core 묶음(고치지 않음)

core는 버전 하한만 적혀 있다. 이 프로젝트를 확인한 버전은 이렇다.

| 패키지 | 버전 |
|---|---|
| Python | 3.12.10 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |
| pandas | 3.1.2 |
| pytest | 9.2.0 |
| jupyter | 1.1.1 |
| jupyterlab | 4.6.7 |
| nbconvert | 7.18.0 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| ipykernel | 7.4.0 |
| ruff | 0.17.7 |

numpy는 core에 있지만 `mini_agent`는 쓰지 않는다. 노트북이 pandas와 matplotlib을 쓴다.

## GPU 기록의 환경

`step06-eval-trace/logs/served_trials.jsonl`은 위 환경이 아니라 GPU용 container에서 vLLM 서버를 띄우고 같은 container 안에서 `python -m mini_agent served`를 돌린 결과다. 환경은 `step06-eval-trace/logs/README.md`에 적어 두었다.

| 항목 | 값 |
|---|---|
| 장치 | 24GB GPU 한 장 |
| 서버 | vLLM 0.34.0, `--enable-auto-tool-choice --tool-call-parser hermes --max-model-len 8192` |
| 모델 | Qwen/Qwen3-0.6B(bf16, 생각 끔) |
| Python | 3.12.3 |
| openai | 3.51.0(container에 든 버전) |
| torch | 2.14.0(CUDA 13.0) |
| transformers | 5.22.2 |

`OpenAICompatLLM`은 `chat.completions.create`의 인자(`model`, `messages`, `tools`, sampling 값, `extra_body`)와 응답의 `tool_calls`, `usage`만 쓴다. 실제 서버에 물은 것은 openai 3.51.0이다. 3.68.0에서는 `connect`로 client를 만들고 `create`가 같은 인자를 받는 것까지만 확인했다. 응답을 읽는 코드는 `tests/test_openai_compat.py`가 같은 꼴의 가짜 client로 지킨다.

## 루트에 더할 때 함께 볼 것

- pytest: 루트의 `testpaths = ["projects"]`에 이 프로젝트가 들어 있어 `make test`(`uv run pytest`)가 이 프로젝트의 테스트 696개도 돈다. 그 가운데 선택 테스트 10개는 `QWEN3_TOKENIZER`가 없으면 건너뛴다. 이 브랜치에서 `uv run pytest`는 두 프로젝트를 합쳐 1254개 통과, 10개 건너뜀이다. 프로젝트의 `conftest.py`가 단계마다 `mini_agent`를 갈아 끼우므로 `--import-mode=importlib`와 함께 돈다.
- CI: core만으로 테스트와 노트북 7개가 모두 돈다. step06 노트북의 GPU 셀은 `skip-execution` 꼬리표가 있어 nbconvert가 건너뛰고, 저장해 둔 출력을 그대로 둔다. 그다음 셀이 기록 파일을 CPU에서 다시 채점한다.
- `uv.lock`: 묶음을 더한 뒤 `uv lock`으로 다시 만든다. transformers는 선택 테스트에만 쓰므로 CI 기본 설치에는 넣지 않아도 된다.
