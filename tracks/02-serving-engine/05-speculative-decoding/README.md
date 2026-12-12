# 05. speculative decoding: target model 한 번에 token이 몇 개 나올까

## 배우는 것
- 수락 규칙 min(1, p/q)와 거절 뒤 분포 max(0, p − q)는 나온 token의 분포를 target과 같게 둔다. 글의 다섯 token 분포에서 α = 0.70이고, 20만 번 뽑은 빈도와 p의 차이는 최대 0.0011이다.
- α가 위치마다 독립이면 확인 한 번의 기대 token 수는 (1 − α^(γ+1)) / (1 − α)로 1/(1 − α)를 넘지 못한다. α 0.8, c 0.1이면 γ = 6이 가장 빠르다(2.47배).
- n-gram(prompt lookup)은 모델 없이 끝 n token과 같은 줄을 앞에서 찾아 그 뒤를 draft로 낸다. 글의 JSON 예제는 target 호출이 10번에서 5번으로 준다.
- vLLM의 mean acceptance length = 1 + 받아들인 draft / 확인 횟수가 확인 한 번에 나오는 token 수다. 글의 두 요청은 4.00과 1.26이다.
- 24GB GPU 한 장의 Qwen3-0.6B에서 n-gram(draft 3개, n-gram 2~4)을 켜면, 코드를 다시 쓰는 요청은 mean acceptance length 3.24에 TPOT가 2.50 ms에서 0.86 ms로, 새 이야기를 쓰는 요청은 1.80에 2.49 ms에서 1.41 ms로 준다.

## 준비
- 앞 lesson: 01(prefill과 decode, TPOT), 02(KV cache 크기).
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다. 노트북의 Step 5는 저장된 GPU 기록(`logs/`)을 읽기만 한다. 기록을 새로 만들려면 [GPU 24GB]와 `../gpu/run_lesson.sh`가 필요하다.
- 파일
  - `spec_decode.py`: 수락 규칙(`accept_rule`, `sample_once`, `empirical`), 기대 token 수와 속도(`expected_tokens`, `speedup`, `ops_factor`, `best_gamma`), n-gram draft와 greedy 확인(`ngram_draft`, `verify_greedy`, `prompt_lookup`), vLLM 지표(`SpecStats`, `stats_from_histogram`, `stats_from_metrics`, `stats_delta`).
  - `run.py`: 수락 규칙 표, γ 표, JSON 예제의 호출 표, vLLM 글의 지표를 출력한다.
  - `test_spec_decode.py`: 세 글의 표와 GPU 기록의 숫자를 지키는 테스트.
  - `walkthrough.ipynb`: 작은 예부터 GPU 기록까지 따라가는 노트북.
  - `exercises.md`, `solutions/`: 과제와 답, 답을 확인하는 코드.
  - `logs/`: GPU 실행 기록. `env.txt`(실행 환경), `l05-{base,ngram}.jsonl`(요청별 TTFT·TPOT·e2e), `l05-*.after-{copy,free}.metrics.txt`(묶음마다 읽은 `/metrics`), `l05-*.server-excerpt.log`(서버 시작 로그의 요점).

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/02-serving-engine/05-speculative-decoding
uv run python run.py                          # 글의 값: α 0.8, c 0.1, K 3, n-gram 1~2
uv run python run.py --alpha 0.6 --c 0.3      # 가장 좋은 γ가 짧아진다
uv run python run.py --min-n 2 --max-n 4      # GPU 기록과 같은 n-gram 길이
uv run pytest                                 # 글과 기록의 숫자를 지키는 테스트
uv run python -m solutions.check              # 과제 답 확인
uv run jupyter lab walkthrough.ipynb
```

GPU 기록을 다시 만들 때(24GB GPU 한 장, vLLM 0.34.0 이미지와 Qwen3-0.6B를 미리 받아 둔다):

```bash
GPU=0 bash ../gpu/run_lesson.sh 05 ./out   # n-gram을 끄고 켠 서버를 차례로 띄워, copy·free prompt를 3번씩 보낸다
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `spec_decode.py` 머리 docstring | 논문과 vLLM의 어느 곳에 대응하는지, 줄인 것 |
| 2 | `spec_decode.py` `accept_rule`, `empirical` | 수락 경로 + 거절 경로 = p가 되는 까닭 |
| 3 | `spec_decode.py` `expected_tokens`, `speedup`, `best_gamma` | 기대 token 수의 합과 step 비용 γc + 1 |
| 4 | `spec_decode.py` `ngram_draft` | 긴 n부터, 끝 조각 자신은 빼고, 가장 오른쪽을 고르는 규칙 |
| 5 | `spec_decode.py` `verify_greedy`, `prompt_lookup` | 처음 틀린 곳에서 target의 token으로 바꾸고, 다 맞으면 덤 하나 |
| 6 | `spec_decode.py` `SpecStats`, `stats_from_metrics`, `stats_delta` | vLLM 카운터 셋과 위치별 수, 두 시점의 차이로 요청 묶음의 몫을 얻는 법 |
| 7 | `../gpu/client.py` `cmd_text`, `cmd_metrics` | GPU 기록을 만든 요청과 `/metrics` 읽기 |

## 바꿔 보기
1. `--alpha 0.9 --c 0.05`로 가장 좋은 γ와 상한 1/(1 − α)가 어떻게 바뀌는지 본다.
2. `--min-n 2 --max-n 4`로 JSON 예제를 돌리면 호출이 6번으로 는다. 끝 2 token이 앞에 나와야 draft를 내기 때문이다. 대신 draft 6개 중 4개가 맞아(66.7%) 글의 1~2(55.6%)보다 잘 맞는다.
3. `--k 5`로 draft를 길게 내면 호출이 4번으로 준다. 이 모형은 확인할 위치가 늘어나는 비용을 세지 않는다는 점을 함께 적는다.

## 예상 결과
`uv run python run.py`의 출력(앞 세 부분).

```
token   q     p     수락확률  p'
맑다     0.20  0.40  1.000    0.667
흐리다    0.45  0.25  0.556    0.000
춥다     0.10  0.20  1.000    0.333
덥다     0.20  0.10  0.500    0.000
좋다     0.05  0.05  1.000    0.000
α = 0.70

α = 0.8, c = 0.1
    γ  기대 token  step 비용  Speedup
    1       1.80       1.1     1.64
    2       2.44       1.2     2.03
    4       3.36       1.4     2.40
    6       3.95       1.6     2.47
    8       4.33       1.8     2.40
   12       4.73       2.2     2.15
   16       4.89       2.6     1.88
Speedup이 가장 큰 γ = 6 (2.47배), 상한 1/(1 - α) = 5.00

호출  n  초안                          수락  확정된 token
   1  0  (없음)                         0/0  {
   2  1  "name" : "kim"               2/3  "name" : "lee"
   3  0  (없음)                         0/0  ,
   4  1  "city" : "seoul"             3/3  "city" : "seoul" }
   5  2  name을 lee로 바꿔                0/3  <eos>
target 호출 5번으로 token 10개, 초안 9개 중 5개 수락(55.6%)
```

- 마지막 부분은 vLLM 글의 두 요청이다. copy는 확인 12번, acceptance rate 1.000, mean acceptance length 4.00, target forward 13번이고, free는 확인 38번, 0.088, 1.26, 39번이다.
- GPU 기록(24GB GPU 한 장, vLLM 0.34.0, Qwen3-0.6B, util 0.35, 요청을 하나씩 차례로 3번, output 256 token, 값은 중앙값):

| prompt | 확인 | draft 중 받아들인 수 | mean acceptance length | TPOT 끔 → 켬 | e2e 끔 → 켬 |
|---|---|---|---|---|---|
| copy(265 token, 코드를 그대로 다시 쓰기) | 238번 | 714개 중 534개(74.8%) | 3.24 | 2.50 → 0.86 ms | 650 → 231 ms |
| free(41 token, 새 이야기) | 430번 | 1,290개 중 345개(26.7%) | 1.80 | 2.49 → 1.41 ms | 641 → 368 ms |

- 위치별로 받아들인 수는 copy 189, 177, 168, free 126, 117, 102다. 앞 위치가 맞으면 다음 위치는 0.87~0.95의 비율로 맞는다. 위치마다 독립이라는 식은 mean acceptance length를 2.73, 1.36으로 작게 어림한다.
- 켠 서버의 KV cache는 792 block(50,688 token)으로 끈 서버의 856 block(54,784 token)보다 적다. warmup 뒤 잡아 둔 activation 몫이 0.52 GiB에서 0.88 GiB로 커졌다.
- `uv run pytest`는 이 폴더의 테스트 36개가 모두 통과한다.

GPU 기록은 측정 환경 하나의 값이다. 0.6B 모델은 확인 step이 거의 공짜라 많이 틀려도 손해가 작다. 큰 모델이나 요청이 많은 서버에서는 확인 step이 무거워져 결과가 달라질 수 있다. 비교할 때는 같은 환경에서 speculative decoding만 켜고 끈 값끼리 본다.

## 더 읽기
- 블로그 글: 「speculative decoding을 켜면 큰 모델 한 번에 token이 몇 개 나올까? (vLLM에서 켜고 세기)」, 「모델 없이 추측 디코딩을 할 수 있을까? (n-gram과 prompt lookup)」, 「Speculative Decoding」 ([blog.dorae222.com](https://blog.dorae222.com))
- Leviathan 외, "Fast Inference from Transformers via Speculative Decoding", ICML 2023. https://arxiv.org/abs/2211.17192
- vLLM 문서, N-Gram: https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/speculative_decoding/n_gram.md
- vLLM 문서, Acceptance Metrics: https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/speculative_decoding/acceptance_metrics.md
- vLLM n-gram draft kernel(v0.34.0): https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py
- vLLM spec decode 지표(v0.34.0): https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/spec_decode/metrics.py
