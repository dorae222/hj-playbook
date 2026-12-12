# 03. Attention: Query, Key, Value와 미래를 가리는 mask

## 배우는 것
- attention은 `softmax(Q Kᵀ / √d + M) V` 한 줄이라는 것. "나는 사과를 먹고 싶다"에서 '싶다'는 앞 token을 0.3112, 0.1888, 0.1888, 0.3112의 비율로 읽는다.
- causal mask는 score의 대각선 위에 −∞를 더하는 한 줄이고, 그 덕에 뒤 token을 바꿔도 앞 token의 출력이 그대로라는 것. 학습(문장을 한 번에)과 생성(한 token씩)이 같은 계산이 되는 까닭이다.
- Qwen3-0.6B의 attention 함수를 감싸 q, k, v를 꺼내면, 28 layer × 16 head 모두 numpy 식과 1e-5 안에서 같다는 것.

## 준비
- 앞 lesson: 02(token이 벡터가 되는 곳).
- 실행 환경: [CPU]. 메모리 약 4GB(Qwen3-0.6B를 float32로 올린다).
- 실제 모델 파일: Qwen3-0.6B, GPT-2. 없으면 그 테스트와 노트북 셀은 건너뛴다. 받기: `python ../real_model.py --download`

## 돌리기
```bash
cd tracks/01-llm-foundations/03-attention
python run.py                                      # mask 없음과 causal mask의 weight 표
python run.py --swap peel --fill -10               # '먹고'를 '깎고'로, mask에 −10
python run.py --model qwen3 --layer 0 --head 0     # 실제 head 하나를 numpy로 다시 계산
python -m pytest
jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `attention.py` `project` | 같은 입력에 세 행렬을 곱해 Q, K, V를 만드는 한 줄 |
| 2 | `attention.py` `scores`, `softmax` | √d로 나누는 곳, 최댓값을 빼고 exp하는 까닭 |
| 3 | `attention.py` `attention` | mask를 score에 **더하는** 한 줄(실제 구현과 같다) |
| 4 | `attention.py` `causal_mask` | `np.triu(…, k=1)`: 대각선 위만 True |
| 5 | `../real_model.py` `capture_attention` | 모델 코드를 고치지 않고 attention 함수의 입력과 출력을 기록하는 법 |
| 6 | `tests/test_real_attention.py` | Query head `h`가 KV head `h // 2`를 읽는다는 것 |

## 바꿔 보기
1. `--fill`: −10, −100, −1e9를 차례로 넣는다. 가린 칸에 새는 weight는 각각 얼마일까?
2. `--swap pizza`와 `--swap peel`: 바꾼 token보다 앞의 token 출력은 mask가 있을 때와 없을 때 각각 바뀔까?
3. `--model qwen3 --layer 27 --head 7 --text "The cat sat down on the mat because it was tired"`: 깊은 layer의 head는 weight를 주로 어느 token에 줄까?

## 예상 결과
`python run.py`의 출력 일부.

```
== causal mask(가린 칸에 -inf 더함): attention weight ==
               나는      사과를       먹고       싶다
      나는   1.0000   0.0000   0.0000   0.0000
     사과를   0.6225   0.3775   0.0000   0.0000
      먹고   0.4519   0.2741   0.2741   0.0000
      싶다   0.3112   0.1888   0.1888   0.3112
출력:
 [[1.     0.     1.     1.    ]
 [1.     0.7551 0.6225 1.    ]
 [1.     1.0963 0.4519 0.7259]
 [1.     0.7551 0.6225 1.1225]]
```

- '먹고'를 '깎고'로 바꾸면 출력 변화는 mask 없이 0.2309, 0.3875, 0.3052, 0.1888이고, mask가 있으면 0, 0, 0.4581, 0.1888이다.
- −∞ 대신 −10을 더하면 가린 칸에 4.540e-05가 샌다.
- Qwen3: 448개 head의 차이 최댓값이 1e-5 아래, 대각선 위 weight는 정확히 0. GPT-2: layer 0 head 0의 두 번째 행 0.7043, 0.2957, 마지막 token을 바꾸면 마지막 layer 차이 8.7369(앞 세 token은 0).
- `python -m pytest`는 테스트 12개가 모두 통과한다(모델 파일이 없으면 5개는 건너뛴다).

## 더 읽기
- 블로그 글: 「Attention은 token끼리 정보를 어떻게 주고받을까? (Query, Key, Value)」 ([blog.dorae222.com](https://blog.dorae222.com))
- 블로그 글: 「미래를 가리는 한 줄: Masked(causal) Attention」 ([blog.dorae222.com](https://blog.dorae222.com))
- Vaswani et al., "Attention Is All You Need", NeurIPS 2017, 3.2.1절과 3.2.3절: https://arxiv.org/abs/1706.03762
- Qwen3 `eager_attention_forward`(score에 mask를 더하고 float32로 softmax): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L177
- Qwen3 `Qwen3Attention.forward`(q_norm, RoPE, attention 함수 호출): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L234
- PyTorch `scaled_dot_product_attention`: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
