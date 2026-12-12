# 07. LM head와 sampling: hidden state에서 다음 token까지

## 배우는 것
- LM head는 hidden state를 vocab의 행마다 내적하는 행렬 하나라는 것. h = (−1, −1, 1, −1)을 다섯 행과 내적하면 logits (3, 1, −1, −1, −2)이고, softmax 뒤 `<eos>`가 0.848이다. logit 차이 2는 확률 e² = 7.389배다.
- 학습은 모든 위치의 logits를 쓰고 생성은 마지막 행 하나만 쓴다는 것. 그래서 `logits_to_keep=1`로 prompt 1,000 token의 logits를 201.0 MB에서 0.20 MB(GPT-2)로 줄인다.
- temperature는 순위를 두고 분포 모양만 바꾸고, top-k와 top-p는 꼬리를 자른다는 것. 같은 top-p 0.9가 T 0.5에서는 2개, T 2에서는 3개를 남긴다. 함께 쓰면 Hugging Face 순서(T → top-k → 다시 정규화 → top-p)가 결과를 바꾼다(T 1, k 2, p 0.6 → 1개).
- Qwen3-0.6B의 LM head는 embedding과 같은 행렬(tied)이고 모델의 26.1%이며, generation_config(T 0.6, top-k 20, top-p 0.95)가 실제 분포에서 몇 개를 남기는지.

## 준비
- 앞 lesson: 02(embedding 행렬), 06(`rms_norm`). `real_lm_head.py`가 lesson 06의 `rms_norm`을 그대로 가져다 쓴다.
- 실행 환경: [CPU]. 메모리 약 4GB(Qwen3-0.6B를 float32로 올린다).
- 실제 모델 파일: Qwen3-0.6B. 없으면 그 테스트와 노트북 셀은 건너뛴다. 받기: `python ../real_model.py --download`

## 돌리기
```bash
cd tracks/01-llm-foundations/07-lm-head-sampling
python run.py                                  # 글의 예제: LM head, 분포 고치기, 10,000번 뽑기
python run.py --temperature 0.5 --top-p 0.9    # 표 맨 아래에 내 설정 한 줄
python run.py --top-k 2 --top-p 0.6            # top-k와 top-p를 함께(HF 순서)
python run.py --model qwen3                    # 실제 LM head와 generation_config
python -m pytest
jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `lm_head.py` `lm_logits`, `softmax` | `h @ weight.T` 한 줄이 LM head 전부라는 것, weight가 [vocab, hidden]인 까닭 |
| 2 | `lm_head.py` `HeadSize`, `logits_bytes` | head 크기 hidden × vocab, logits 메모리 위치 × vocab × 4 byte |
| 3 | `sampling.py` `shape` | temperature → top-k → 다시 정규화 → top-p의 순서와 `searchsorted`로 자르는 곳 |
| 4 | `sampling.py` `draw_counts` | generator 하나를 설정마다 차례로 써야 글과 같은 횟수가 나오는 까닭 |
| 5 | `real_lm_head.py` `run_with_norm_input`, `numpy_logits` | final norm의 입력을 hook으로 꺼내고, embedding의 전치를 곱해 HF logits를 다시 만드는 법 |
| 6 | `real_lm_head.py` `hf_warp`, `tests/test_real_lm_head.py` | HF warper 세 개를 generate()와 같은 순서로 거는 법, tied와 `logits_to_keep` 확인 |

## 바꿔 보기
1. `--temperature`: 0.1, 1, 5를 넣는다. T 5에서 샐러드는 라면에 얼마나 가까워질까? greedy의 답은 바뀔까?
2. `--top-p`: 0.5, 0.95, 0.99를 넣는다. T 1에서 각각 몇 개가 남을까? 누적 확률 0.532, 0.855, 0.974로 먼저 맞혀 본다.
3. `--top-k 2 --top-p`와 `--model qwen3`: top-p를 0.6에서 0.7로 올리면 손 예제에서 남는 수가 바뀔까? 실제 Qwen3에서 `--temperature 1.5 --top-p 0.95`로 top-k 없이 걸면 몇 개가 남을까?

## 예상 결과
`python run.py`의 출력 일부.

```
== 1. '먹었다' 위치의 hidden state와 LM head의 행마다 내적 ==
  <eos> (-1)(-1) + (-1)(-1) + (1)(1) + (-1)(0) = 3
확률 <eos> 0.848 나는 0.115 밥을 0.016 빵을 0.016 먹었다 0.006
확률 비 <eos>/나는 = 7.389 (e^2 = 7.389)

== 4. LM head 크기와 prompt 1,000 token의 logits(float32) ==
GPT-2           38,597,376개 (31.0%)  모든 위치 201.0 MB, 마지막 0.20 MB
Qwen2.5-0.5B   136,134,656개 (27.6%)  모든 위치 607.7 MB, 마지막 0.61 MB
Qwen3-0.6B     155,582,464개 (26.1%)  모든 위치 607.7 MB, 마지막 0.61 MB

== 5. 분포 고치기 == 라면 치킨 피자 샐러드
T = 0.5                  0.704   0.259   0.035   0.002   남은 token 4개
top-p = 0.9              0.547   0.331   0.122   0.000   남은 token 3개
T = 0.5, top-p = 0.9     0.731   0.269   0.000   0.000   남은 token 2개

== 6. 10,000번 뽑은 횟수 (seed 0) ==
T = 1                   5292    3277    1168     263
T = 1, top-p = 0.9      5474    3304    1222       0
```

- 글의 숫자: 세 위치의 logits는 앞 글의 표와 같고 가장 높은 확률은 0.624, 0.905, 0.848이다. 분류 head는 (2, −2) → 0.982. T 1의 누적 확률은 0.532, 0.855, 0.974, 1.
- 실제 Qwen3: numpy로 다시 계산한 logits와 Hugging Face의 차이는 3e-5다. 'The cat sat down' 다음은 " on" 0.373이고, generation_config는 4개, T 1·top-k 20·top-p 0.95는 10개, top-p 0.95만 걸면 39개를 남긴다.
- `python -m pytest`는 테스트 26개가 모두 통과한다(모델 파일이 없으면 6개는 건너뛴다).

## 더 읽기
- 블로그 글: 「마지막 hidden state는 어떻게 다음 token이 될까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- 블로그 글: 「다음 token은 어떻게 고를까? (greedy, temperature, top-k, top-p)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Holtzman et al., "The Curious Case of Neural Text Degeneration", ICLR 2020: https://arxiv.org/abs/1904.09751
- Press and Wolf, "Using the Output Embedding to Improve Language Models", EACL 2017: https://arxiv.org/abs/1608.05859
- Qwen3 `lm_head`와 `logits_to_keep`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L443
- warper를 거는 순서(`_get_logits_processor`): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/generation/utils.py#L1648
- `TopPLogitsWarper`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/generation/logits_process.py#L502
