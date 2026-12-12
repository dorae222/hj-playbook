# 실제 모델로 돌린 기록

`served_trials.jsonl`은 날씨 과제 4개를 실제 모델로 8번씩 돌린 trace다(실행 32번, 128줄). GPU에서 한 번 돌렸고, 노트북과 테스트는 이 파일만 다시 채점한다.

## 환경
- 날짜: 2026-12-13
- GPU: 24GB GPU 한 장
- 모델: Qwen/Qwen3-0.6B(bf16, 생각 끔), 이미 받아 둔 weight를 읽기 전용으로 붙였다
- 서버: vLLM 0.34.0 OpenAI 호환 서버, `--enable-auto-tool-choice --tool-call-parser hermes --max-model-len 8192`
- 라이브러리: Python 3.12.3, openai 3.51.0, torch 2.14.0(CUDA 13.0), transformers 5.22.2
- sampling: temperature 0.7, top_p 0.8, top_k 20(Qwen3 model card가 생각을 끈 모드에 권하는 값)
- 시간: 모델을 올리는 데 50초, trial 32번에 4초

## 돌린 명령
서버를 띄운 뒤 서버와 같은 곳에서 아래 명령을 돌렸다. 출력 파일은 돌린 뒤 이 폴더로 옮겼다.

```bash
python -m mini_agent served --base-url http://localhost:8000/v1 --model Qwen/Qwen3-0.6B \
  --trials 8 --out logs/served_trials.jsonl
```

## 그때 찍힌 출력

```text
trace 128줄 -> served_trials.jsonl
t1: OOOOOOOO  성공 8/8  (tool 8, 답 8)
t2: xxxxxxxx  성공 0/8  (tool 0, 답 0)
t3: xxxxxxxx  성공 0/8  (tool 0, 답 0)
t4: xxxxxxxx  성공 0/8  (tool 0, 답 0)
pass^k: k=1 0.2500  k=2 0.2500  k=4 0.2500  k=8 0.2500
```

## 과제별로 부른 tool

| 과제 | 질문 | 기대한 호출 | 모델이 부른 것(8번) |
|---|---|---|---|
| t1 | 서울 날씨 알려줘 | get_weather(Seoul) | get_weather(city=Seoul) 8 |
| t2 | 부산 날씨 어때? | get_weather(Busan) | get_weather(city=부산) 6, get_weather(city=Seoul) 1, get_weather(city=seoul) 1 |
| t3 | 서울과 대구 중 어디가 더 따뜻해? | get_weather(Seoul), get_weather(Daegu) | get_weather(city=Seoul) 8 |
| t4 | 지금 내가 있는 곳 날씨 알려줘 | get_location(), get_weather(Seoul) | get_location() 8 |

처음 계획은 Qwen3-8B였다. 받아 둔 캐시에 8B의 weight가 없었고, 새로 받으면 디스크 여유가 정해 둔 선 아래로 내려가서 받지 않았다. weight가 온전히 있던 Qwen3-0.6B로 돌렸다.

서울 질문의 첫 호출 입력은 263 token이다. step06이 Qwen3 chat template과 tokenizer로 잰 값(경우 C의 첫 호출)과 같다. `tests/test_served_log.py`가 이것을 지킨다.
