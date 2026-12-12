# 05. Multi-head attention, GQA, KV cache 크기

## 배우는 것
- head를 여러 개 두면 head마다 다른 token을 본다는 것. 글의 예제에서 head 하나는 '나는'과 '사과를'에 0.44씩 나누어 주지만, head 둘로 자르면 head 1은 '나는'에, head 2는 '사과를'에 0.849를 준다.
- head 수를 바꿔도 projection의 parameter 수(4d²)와 점수 계산량(T²·d)은 그대로라는 것.
- GQA는 Key와 Value의 head를 줄이고 Query head 여러 개가 한 KV head를 나눠 읽는다는 것. Qwen3-0.6B는 Query head 16개, KV head 8개라 KV head 하나를 Query head 2개가 쓴다.
- KV cache 크기는 2 × layer × KV head × head_dim × byte × token이라는 것. Qwen3-0.6B는 BF16에서 token 하나에 114,688 byte이고, 10,395 token부터 요청 하나의 cache가 weight(1.192 GB)보다 크다.

## 준비
- 앞 lesson: 03(attention과 `capture_attention`), 04(RoPE 뒤의 q, k).
- 실행 환경: [CPU]. 메모리 약 4GB(Qwen3-0.6B를 float32로 올린다).
- 실제 모델 파일: Qwen3-0.6B와 GPT-2. 없으면 그 테스트와 노트북 셀은 건너뛴다. 받기: `python ../real_model.py --download`

## 돌리기
```bash
cd tracks/01-llm-foundations/05-multi-head-gqa
python run.py                                         # 글의 예제와 cache 크기 표
python run.py --heads 4 --kv-heads 2 --length 131072  # head 수와 KV head 수, 길이를 바꾼다
python run.py --model qwen3 --layer 13                # 실제 layer의 GQA를 numpy로 다시 계산
python -m pytest
jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mha.py` `attend`, `multi_head` | Query, Key, Value를 head 수로 잘라 따로 attention하고 이어 붙이는 곳 |
| 2 | `mha.py` `attention_cost` | head 수가 parameter와 계산량에 들어가지 않는 까닭 |
| 3 | `mha.py` `repeat_kv`, `gqa` | KV head를 Query head 수만큼 늘리는 순서(0, 0, 1, 1, …) |
| 4 | `kv_cache.py` `KVShape` | token 하나의 cache를 byte로 세는 식과, 메모리에 들어가는 요청 수 |
| 5 | `real_gqa.py` `capture_attn_block`, `cache_report` | 실제 attention block의 출력과 DynamicCache의 모양 |
| 6 | `tests/test_real_gqa.py` | numpy `gqa`와 o_proj가 Qwen3 세 layer의 출력과 같은지 |

## 바꿔 보기
1. `--heads 4`: head 4개로 자르면 Query 조각이 0인 head는 어떤 weight를 낼까? 이어 붙인 값은 head 2개일 때보다 나아질까?
2. `--kv-heads 1`, `--kv-heads 16`: KV head를 1개(MQA), 16개(MHA)로 바꾸면 40,960 token의 cache는 몇 배가 될까?
3. `--model qwen3 --layer 0`, `--layer 27`: 첫 layer와 마지막 layer에서도 numpy GQA의 차이가 1e-5 안에 들까? `repeat_kv`를 `np.tile`로 바꾸면 차이는 얼마가 될까?

## 예상 결과
`python run.py`의 출력.

```
== head 1개 (d_head = 4) ==
  head 1 weight {'나는': 0.44, '어제': 0.06, '사과를': 0.44, '먹었다': 0.06}
  이어 붙인 값 [1.321 0.5   0.5   1.321]  W_O 뒤 [1.821 1.821 0.5   1.321]
== head 2개 (d_head = 2) ==
  head 1 weight {'나는': 0.849, '어제': 0.05, '사과를': 0.05, '먹었다': 0.05}
  head 2 weight {'나는': 0.05, '어제': 0.05, '사과를': 0.849, '먹었다': 0.05}
  이어 붙인 값 [1.749 0.1   0.1   1.749]  W_O 뒤 [1.849 1.849 0.1   1.749]

== KV cache, BF16 ==
모델                     token당 byte       1,024       4,096      32,768      40,960
Qwen2.5-7B(KV 4)            57,344      0.059G      0.235G      1.879G      2.349G
Qwen3-0.6B(KV 8)           114,688      0.117G      0.470G      3.758G      4.698G
Qwen3-0.6B(KV 16)          229,376      0.235G      0.940G      7.516G      9.395G
```

- 글의 표: GPT-2는 token 하나에 18,432 값(float32 73,728 byte), Qwen2.5-7B는 57,344 byte로 MHA였다면 7배(401,408 byte)다. 80GB GPU 한 장에서 weight를 빼면 64.77 GB가 남고, 32,768 token 요청은 GQA로 34개, MHA로 4개 들어간다.
- 실제 Qwen3: numpy `gqa`와 Hugging Face의 차이가 1e-5 안이고, KV head를 늘리는 순서를 틀리면(`np.tile`) 46.5 넘게 틀린다. "The cat sat down"의 cache는 float32로 917,504 byte, layer 0의 Key 모양은 (1, 8, 4, 128)이다.
- `python -m pytest`는 테스트 24개가 모두 통과한다(모델 파일이 없으면 6개는 건너뛴다).

## 더 읽기
- 블로그 글: 「head를 여러 개 두면 무엇이 달라질까? (Multi-Head Attention)」 ([blog.dorae222.com](https://blog.dorae222.com))
- 블로그 글: 「KV cache는 메모리를 얼마나 쓸까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Vaswani et al., "Attention Is All You Need", NeurIPS 2017, 3.2.2절: https://arxiv.org/abs/1706.03762
- Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need", 2019(MQA): https://arxiv.org/abs/1911.02150
- Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", EMNLP 2023: https://arxiv.org/abs/2305.13245
- Qwen3 `repeat_kv`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L165
- Qwen3 `eager_attention_forward`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L177
- Qwen3 `Qwen3Attention`(q_proj부터 o_proj까지): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L203
