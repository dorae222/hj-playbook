# 01-llm-foundations

언어 모델이 문장 하나를 받아 다음 token을 고르고, 학습에서 그 계산을 고치기까지의 부품을 여덟 lesson으로 나눠 만든다.
lesson마다 세 번 같은 값을 낸다. 먼저 numpy로 글의 작은 예제를 손으로 계산하고, 같은 값을 PyTorch나 Hugging Face로 다시 내고, 마지막으로 실제 모델 Qwen3-0.6B의 config와 weight로 확인한다.
lesson은 블로그 글 한두 편과 짝을 이루고, 글에 나온 숫자는 테스트가 지킨다.

## 목차

- [lesson](#lesson)
- [돌리기](#돌리기)
- [lesson 폴더 하나의 틀](#lesson-폴더-하나의-틀)
- [실제 모델과 버전](#실제-모델과-버전)

## lesson

[00-overview.ipynb](00-overview.ipynb)는 여덟 lesson의 함수를 이어 'The cat sat down'을 Qwen3-0.6B 전체에 numpy로 통과시키고(Hugging Face logits와 1e-4 안), lesson마다의 핵심 숫자를 한 표로 모은다.

| lesson | 배우는 것 | 노트북 | 짝이 되는 블로그 글 | 환경 |
|---|---|---|---|---|
| [01-tokenizer-bpe](01-tokenizer-bpe/) | BPE merge를 손으로 10번, byte 256개 + 정규식 조각으로 GPT-2·Qwen3 tokenizer와 같은 id 내기 | [walkthrough](01-tokenizer-bpe/walkthrough.ipynb) | 토크나이저는 문장을 어떻게 자를까? (BPE를 손으로 한 번) | [CPU] |
| [02-embedding](02-embedding/) | embedding은 행 꺼내기(= one-hot × 행렬), gradient는 나온 행에만, safetensors header를 직접 읽기 | [walkthrough](02-embedding/walkthrough.ipynb) | token id는 어떻게 벡터가 될까? / HuggingFace에서 받은 모델 폴더에는 무엇이 들어 있을까? (config.json, tokenizer.json, safetensors) | [CPU] |
| [03-attention](03-attention/) | `softmax(QKᵀ/√d + M)V`, causal mask, Qwen3 28 layer × 16 head를 numpy로 | [walkthrough](03-attention/walkthrough.ipynb) | Attention은 token끼리 정보를 어떻게 주고받을까? (Query, Key, Value) / 미래를 가리는 한 줄: Masked(causal) Attention | [CPU] |
| [04-position-rope](04-position-rope/) | attention이 순서를 모르는 것, RoPE가 거리만 남기는 것, PI와 YaRN, Qwen3의 칸 i·i + 64 쌍 | [walkthrough](04-position-rope/walkthrough.ipynb) | Attention은 왜 순서를 모를까? (sinusoidal과 학습형 position embedding) / RoFormer: Enhanced Transformer with Rotary Position Embedding / 학습한 길이보다 긴 문장은 어떻게 읽을까? (YaRN) | [CPU] |
| [05-multi-head-gqa](05-multi-head-gqa/) | head 나누기, GQA(Query head 16, KV head 8), KV cache 크기 114,688 byte/token | [walkthrough](05-multi-head-gqa/walkthrough.ipynb) | head를 여러 개 두면 무엇이 달라질까? (Multi-Head Attention) / KV cache는 메모리를 얼마나 쓸까? | [CPU] |
| [06-transformer-block](06-transformer-block/) | RMSNorm, SwiGLU, QK-Norm, Qwen3 decoder layer를 numpy로, parameter 596,049,920 | [walkthrough](06-transformer-block/walkthrough.ipynb) | 요즘 Transformer block은 무엇이 바뀌었을까? (RMSNorm과 SwiGLU) / Query와 Key도 정규화하면? (QK-Norm과 학습 안정성) | [CPU] |
| [07-lm-head-sampling](07-lm-head-sampling/) | LM head 내적, tied weight, temperature·top-k·top-p와 Hugging Face의 순서, generation_config | [walkthrough](07-lm-head-sampling/walkthrough.ipynb) | 마지막 hidden state는 어떻게 다음 token이 될까? / 다음 token은 어떻게 고를까? (greedy, temperature, top-k, top-p) | [CPU] |
| [08-training-step](08-training-step/) | 학습 루프 다섯 줄, zero_grad, 계산 그래프, next-token cross-entropy, AdamW 한 step의 메모리 | [walkthrough](08-training-step/walkthrough.ipynb) | 학습 코드 한 바퀴: forward에서 optimizer.step()까지 / loss.backward()를 부르면 무슨 일이 일어날까? (grad_fn과 계산 그래프) | [CPU], 실제 모델 학습 기록만 [GPU 24GB] |

블로그 글은 모두 [blog.dorae222.com](https://blog.dorae222.com)에 있다. [GPU 24GB]인 것은 08의 Qwen3-0.6B 학습 한 step 하나이고, 그 결과는 `08-training-step/logs/`에 있어 테스트와 노트북은 GPU 없이 기록을 읽는다.

lesson은 앞 lesson의 함수를 가져다 쓴다(06은 04의 RoPE와 05의 GQA, 07은 06의 RMSNorm, 08은 07의 예제). 순서대로 읽는 것을 권한다.

## 돌리기

이 track은 저장소 기본 묶음(core)에 더해 PyTorch와 Hugging Face 라이브러리가 필요하다. 묶음 이름과 고정한 버전은 [DEPENDENCIES.md](DEPENDENCIES.md)에 있다.
그 묶음이 `pyproject.toml`에 들어가기 전에는 아래처럼 설치한다.

```bash
uv sync                                    # 저장소 기본 묶음(core), Python 3.12
uv pip install torch==2.15.0 transformers==5.27.1 tokenizers==0.23.3 \
  safetensors==0.8.0 huggingface_hub==2.7.0 regex==2026.12.10
uv run python tracks/01-llm-foundations/real_model.py --download   # Qwen3-0.6B(약 1.5GB), GPT-2(약 0.6GB)
```

- `uv sync`를 다시 하면 `uv pip install`로 넣은 것이 지워진다. 그때는 두 번째 줄을 다시 돌린다.
- Linux에서 GPU 없이 쓰면 `uv pip install`에 `--index-url https://download.pytorch.org/whl/cpu`를 붙여 CPU용 torch를 받는다.
- 모델 파일은 Hugging Face 캐시에 받는다. 다른 폴더에 두었다면 `QWEN3_DIR`, `GPT2_DIR` 환경 변수에 그 폴더를 적는다. 파일이 없으면 실제 모델을 쓰는 테스트와 노트북 셀만 건너뛴다.

전체 테스트와 검사는 저장소 루트에서 돌린다. 저장소의 `make test`는 `projects/`만 돌리므로 track은 경로를 준다.

```bash
uv run pytest tracks/01-llm-foundations     # 8 lesson, 테스트 164개(모델 파일이 없으면 38개 건너뜀)
uv run ruff check && uv run ruff format --check
make nb P=tracks/01-llm-foundations        # 노트북 9개를 다시 실행해 출력까지 저장
```

lesson 하나는 그 폴더에서 돌린다.

```bash
cd tracks/01-llm-foundations/03-attention
uv run python run.py                  # 글의 예제를 그대로 찍는다. 옵션은 lesson README의 '돌리기'
uv run python run.py --model qwen3    # 실제 모델로 확인(01, 02는 --model gpt2도 된다)
uv run pytest                         # 글의 숫자를 지키는 테스트
uv run python solutions/check.py      # exercises.md 답 확인
uv run jupyter lab walkthrough.ipynb
```

## lesson 폴더 하나의 틀

| 파일 | 하는 일 |
|---|---|
| `README.md` | 배우는 것, 준비, 돌리기, 코드 읽는 순서, 바꿔 보기, 예상 결과, 더 읽기 |
| 손계산 모듈(`bpe.py`, `attention.py`, `rope.py` …) | 글의 작은 예제를 numpy로. 함수 하나가 40줄을 넘지 않는다 |
| `real_*.py` | 실제 모델의 weight로 같은 계산을 하고 Hugging Face와 맞추는 코드 |
| `run.py` | 글의 예제와 실제 모델 확인을 순서대로 찍는다 |
| `tests/` | 글의 숫자, 라이브러리와의 일치, 실제 모델과의 일치. assert마다 무엇을 지키는지 주석이 있다 |
| `walkthrough.ipynb` | 개념 → 손으로 → 라이브러리로 → 실제 모델로 → 비교와 분석 → 정리 → 더 해 볼 것. 셀마다 "이 셀에서 볼 것"과 "결과 읽기"가 있다 |
| `exercises.md`, `solutions/` | 과제 세 개와 답, 답을 확인하는 `check.py` |

track 폴더의 `real_model.py`는 모델 파일 찾기와 받기, tensor 읽기, 환경 한 줄을 맡고, `conftest.py`는 모든 lesson 폴더를 import 경로에 넣는다. 모듈 이름은 track 안에서 겹치지 않는다.

## 실제 모델과 버전

- 모델: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) (revision `c1899de`), 비교용으로 [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) (revision `607a30d`).
- 실제 코드 링크는 모두 commit을 고정했다. Hugging Face transformers는 v5.27.1([`aa0bd03`](https://github.com/huggingface/transformers/tree/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3))이다.
- 숫자는 CPU float32(Hugging Face)와 float64(numpy)로 냈다. 비교 허용 오차는 테스트마다 주석에 적었다.
