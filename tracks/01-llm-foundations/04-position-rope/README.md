# 04. 위치: sinusoidal 위치 벡터와 RoPE

## 배우는 것
- attention은 순서를 모른다는 것. "the dog bites man"과 "the man bites dog"에서 'bites'의 출력이 (0.378, 0.622, 0.622, 0.143)으로 같다.
- RoPE는 Query와 Key를 위치만큼 돌려 점수에 **거리만** 남긴다는 것. 장난감 예제의 점수 2.5727은 두 위치를 1000칸 함께 옮겨도 그대로다.
- 학습보다 긴 입력에서 느린 쌍이 못 본 각도로 간다는 것, 그리고 PI와 YaRN이 각도를 줄이는 방법의 차이(거리 1000에서 −2.4650 / 0.0621 / 2.1809).
- Qwen3-0.6B는 base 1,000,000, 칸 $i$와 $i + 64$를 한 쌍으로 돌린다는 것. 이 배치로 돌린 numpy 값이 28 layer 모두 Hugging Face와 같고, 논문의 이웃 쌍 배치로 돌리면 30 넘게 틀린다.

## 준비
- 앞 lesson: 03(attention과 `capture_attention`).
- 실행 환경: [CPU]. 메모리 약 4GB(Qwen3-0.6B를 float32로 올린다).
- 실제 모델 파일: Qwen3-0.6B. 없으면 그 테스트와 노트북 셀은 건너뛴다. 받기: `python ../real_model.py --download`

## 돌리기
```bash
cd tracks/01-llm-foundations/04-position-rope
python run.py                            # 순서, RoPE 점수, 길이 늘리기 표
python run.py --base 500000 --scale 8    # base와 늘리는 배율을 바꿔 본다
python run.py --model qwen3 --shift 1000 # 실제 head의 q, k로 거리만 남는지 확인
python -m pytest
jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `rope.py` `self_attention`, `sinusoidal` | 위치가 없으면 출력이 같은 까닭, sin과 cos을 번갈아 놓는 배치 |
| 2 | `rope.py` `rope_matrix`, `rope_interleaved` | 식 (15)의 블록 회전 행렬과, 행렬 없이 원소끼리 곱하는 식 (34) |
| 3 | `rope.py` `rotate_half`, `rope_half`, `half_order` | Hugging Face의 절반 쌍 배치와 논문 배치가 칸 순서만 다르다는 것 |
| 4 | `extend.py` `ramp`, `yarn_theta`, `yarn_inv_temperature` | 쌍마다 학습 길이 안에서 몇 바퀴 도는지(r)로 늦출지 정하는 곳 |
| 5 | `real_rope.py` `capture_pre_rope` | q_norm, k_norm에 hook을 걸어 RoPE 직전 값을 꺼내는 법 |
| 6 | `tests/test_real_rope.py` | 28 layer 비교와, 이웃 배치가 틀린다는 테스트 |

## 바꿔 보기
1. `--base`: 1000, 10000, 500000을 넣는다. 거리 1000의 RoPE 점수는 base가 클수록 돌리기 전 q·k(3.0)에 가까워질까?
2. `--scale`: 2, 4, 16을 넣는다. YaRN의 temperature 1/t는 배율이 커질수록 어떻게 변하고, 거리 1의 PI 점수는 RoPE와 얼마나 멀어질까?
3. `--model qwen3 --shift 30000`: 실제 head의 점수는 위치를 30000칸 옮겨도 같을까? k만 30000칸 옮기면 점수는 커질까, 작아질까?

## 예상 결과
`python run.py`의 출력 일부.

```
== 2. RoPE 점수 (d = 4, θ = [1.0, 0.01]) ==
   s   함께 옮김   k만 옮김
   0     2.5727     2.5727
   1     2.5727     3.4217
   2     2.5727     3.0000
 100     2.5727    -2.4539
1000     2.5727     1.7823

== 3. 길이 늘리기 (L = 256, s = 4) ==
거리      RoPE        PI      YaRN
   1    3.4217    3.2263    3.3918
   2    2.5727    3.3770    2.5131
   3    1.2702    3.4433    1.1811
1000   -2.4650    0.0621    2.1809
√(1/t) = 1.1386, score에 곱하는 1/t = 1.2965
```

- 위치 벡터를 더하면 'bites'가 'dog'에 주는 weight가 문장 A에서 0.392, 문장 B에서 0.192로 갈린다. PE(m)·PE(m+k)는 m과 상관없이 2.0, 1.5403, 0.5837, 0.0096, 0.3456이다.
- 장난감 RoPE: R(3) q = (−0.99, 0.1411, 1.9691, 1.0595), 쌍별 내적 0.4932 + 2.0796 = 2.5727.
- Qwen3: inv_freq 차이 4e-8, 28 layer의 q, k 차이 1e-4 안, 이웃 배치로는 31.9. head 0의 점수는 거리 2이면 위치와 상관없이 74.1091. 64쌍 가운데 23쌍의 파장이 40,960 token보다 길다.
- `python -m pytest`는 테스트 27개가 모두 통과한다(모델 파일이 없으면 4개는 건너뛴다).

## 더 읽기
- 블로그 글: 「Attention은 왜 순서를 모를까? (sinusoidal과 학습형 position embedding)」 ([blog.dorae222.com](https://blog.dorae222.com))
- 블로그 글: 「RoFormer: Enhanced Transformer with Rotary Position Embedding」 ([blog.dorae222.com](https://blog.dorae222.com))
- 블로그 글: 「학습한 길이보다 긴 문장은 어떻게 읽을까? (YaRN)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Vaswani et al., "Attention Is All You Need", NeurIPS 2017, 3.5절: https://arxiv.org/abs/1706.03762
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021, 식 (15)와 (34): https://arxiv.org/abs/2104.09864
- Peng et al., "YaRN: Efficient Context Window Extension of Large Language Models", 2023: https://arxiv.org/abs/2309.00071
- Qwen3 `Qwen3RotaryEmbedding`(inv_freq, cat(freqs, freqs)): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L86
- Qwen3 `rotate_half`, `apply_rotary_pos_emb`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L132
- transformers `_compute_yarn_parameters`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/modeling_rope_utils.py#L368
