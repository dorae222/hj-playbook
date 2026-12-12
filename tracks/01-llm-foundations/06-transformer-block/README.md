# 06. Transformer block: RMSNorm, SwiGLU, QK-Norm

## 배우는 것
- RMSNorm은 LayerNorm에서 평균 빼기를 없앤 것이라는 것. x = (1, 0, 2, 1)을 RMS 1.2247로 나눠 (0.816, 0, 1.633, 0.816)이 되고, 방향은 그대로다.
- SwiGLU FFN은 gate와 up 두 행렬로 "얼마나 통과시킬지"를 따로 정한다는 것. gate 값 −2인 차원은 SiLU가 −0.238로 줄여 up 값 2를 곱해도 −0.477에 그친다. 너비를 2/3로 줄이면 parameter 수는 ReLU FFN과 같다(48 = 48).
- QK-Norm은 Query와 Key의 길이를 지워 weight가 커져도 score가 커지지 않게 한다는 것. 정규화가 없으면 weight 2배에서 score가 2.83에서 11.31로 커지고, 정규화하면 몇 배든 0.711에 머문다.
- Qwen3-0.6B의 decoder layer를 numpy로 다시 짜면 lesson 03~05의 부품과 이 lesson의 부품이 모두 들어가고, 28 layer의 출력이 Hugging Face와 같다는 것.

## 준비
- 앞 lesson: 04(`rope_half`), 05(`gqa`). `real_block.py`가 두 lesson의 함수를 그대로 가져다 쓴다.
- 실행 환경: [CPU]. 메모리 약 4GB(Qwen3-0.6B를 float32로 올린다).
- 실제 모델 파일: Qwen3-0.6B. 없으면 그 테스트와 노트북 셀은 건너뛴다. 받기: `python ../real_model.py --download`

## 돌리기
```bash
cd tracks/01-llm-foundations/06-transformer-block
python run.py                            # 글의 예제: 정규화, SwiGLU, QK-Norm 표
python run.py --shift 10 --scale 4       # x에 더하는 값과 W_Q·W_K의 배율을 바꾼다
python run.py --gain 1.189               # QK-Norm의 gain
python run.py --model qwen3 --layer 13   # 실제 layer 하나를 numpy로 다시 계산
python -m pytest
jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `block.py` `layer_norm`, `rms_norm` | 평균을 빼느냐만 다르다는 것, eps를 제곱 평균에 더하는 자리 |
| 2 | `block.py` `silu`, `swiglu`, `toy_block` | gate 쪽만 SiLU에 넣고 up에 곱하는 곳, pre-norm block의 두 residual |
| 3 | `block.py` `ffn_params`, `swiglu_hidden` | 행렬 셋이어도 parameter가 같아지는 너비 |
| 4 | `qk_norm.py` `head2_attention` | 정규화를 4칸 전체(OLMo 2)에 거느냐, head마다(Qwen3) 거느냐 |
| 5 | `real_block.py` `attention_part`, `decoder_layer` | Qwen3 layer 하나의 순서: norm → q, k, v → QK-Norm → RoPE → GQA → o_proj → residual → norm → SwiGLU → residual |
| 6 | `real_block.py` `capture_layer_io`, `tests/test_real_block.py` | hook으로 layer 입력과 중간값을 꺼내 비교하는 법 |

## 바꿔 보기
1. `--shift`: 0, 10, 100을 넣는다. x에 큰 값을 더하면 RMSNorm의 출력은 어떤 벡터에 가까워질까? LayerNorm은 달라질까?
2. `--scale`: 4, 100을 넣는다. 정규화가 없는 열의 weight는 1에 얼마나 붙고, QK-Norm을 건 두 열의 weight는 바뀔까?
3. `--gain`: 0.5, 1.189, 2를 넣는다. gain을 두 배로 하면 score는 몇 배가 될까? head마다 거는 열에서 0.849가 돌아오는 gain은 1.189보다 클까, 작을까?

## 예상 결과
`python run.py`의 출력 일부.

```
== 1. LayerNorm과 RMSNorm ==
x          LayerNorm (0.000, -1.414, 1.414, 0.000)  RMSNorm (0.816, 0.000, 1.633, 0.816)
x + 1      LayerNorm (0.000, -1.414, 1.414, 0.000)  RMSNorm (0.943, 0.471, 1.414, 0.943)
x × 3      LayerNorm (0.000, -1.414, 1.414, 0.000)  RMSNorm (0.816, 0.000, 1.633, 0.816)

== 2. SwiGLU FFN ==
h = x + attention (2.000, 0.000, 1.000, 2.000), u = RMSNorm(h) (1.333, 0.000, 0.667, 1.333)
gate g (2.000, -2.000, 0.667, -0.667)  up v (1.333, 2.000, -1.333, 1.333)  SiLU(g)×v (2.349, -0.477, -0.587, -0.302)
FFN 출력 (1.325, -0.532, -0.444, 0.936)  block 출력 (3.325, -0.532, 0.556, 2.936)

== 3. QK-Norm (head 2, '사과를', gain 1) ==
   c |  none score  weight |  all score  weight | head score  weight
 0.5 |     0.707  0.4034 |     2.000  0.7112 |     1.414  0.5783
   1 |     2.828  0.8494 |     2.000  0.7112 |     1.414  0.5783
 1.5 |     6.364  0.9949 |     2.000  0.7112 |     1.414  0.5783
   2 |    11.314  1.0000 |     2.000  0.7112 |     1.414  0.5783
```

- 글의 숫자: OLMo 2 7B의 FFN 너비 8/3 × 4096 = 10,922.67 → 11,008, SwiGLU 135,266,304개 대 ReLU 134,217,728개(1.0078배), block 하나 202,391,552개(FFN 66.8%). QK-Norm의 gain 1.189이면 0.849가 돌아온다.
- 실제 Qwen3: FFN 너비 3,072(hidden의 3배), q_norm·k_norm은 128칸, layer 하나 15,730,944개, 모델 596,049,920개. numpy layer와 Hugging Face의 차이는 28 layer 모두 가장 큰 값의 2e-6 안이다. 첫 token의 residual은 layer 2부터 RMS 206(한 칸에 약 6,520)이다.
- `python -m pytest`는 테스트 30개가 모두 통과한다(모델 파일이 없으면 6개는 건너뛴다).

## 더 읽기
- 블로그 글: 「요즘 Transformer block은 무엇이 바뀌었을까? (RMSNorm과 SwiGLU)」 ([blog.dorae222.com](https://blog.dorae222.com))
- 블로그 글: 「Query와 Key도 정규화하면? (QK-Norm과 학습 안정성)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Zhang and Sennrich, "Root Mean Square Layer Normalization", NeurIPS 2019: https://arxiv.org/abs/1910.07467
- Shazeer, "GLU Variants Improve Transformer", 2020: https://arxiv.org/abs/2002.05202
- Team OLMo, "2 OLMo 2 Furious", 2025: https://arxiv.org/abs/2501.00656
- Dehghani et al., "Scaling Vision Transformers to 22 Billion Parameters", ICML 2023: https://arxiv.org/abs/2302.05442
- Qwen3 `Qwen3RMSNorm`, `Qwen3MLP`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L50
- Qwen3 `q_norm`, `k_norm`(head마다): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L229
- Qwen3 `Qwen3DecoderLayer`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L276
