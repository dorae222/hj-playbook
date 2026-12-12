# 08. 학습 한 step: forward에서 optimizer.step()까지

## 배우는 것
- 학습 루프는 다섯 줄(forward, loss, backward, step, zero_grad)이고 모델 크기와 상관없다는 것. parameter 3개짜리 `nn.Linear(2, 1)`의 첫 batch에서 loss 3.25, gradient [−2.5, 0.5]와 −2.0, step 뒤 weight [0.75, 0.45]와 bias 0.2를 손으로 내고 PyTorch와 맞춘다.
- `zero_grad()`를 빼면 왜 망가지는지. batch 2의 gradient가 [−4.3, −2.45]가 아니라 [−6.8, −1.95]가 되고, epoch 200 뒤 loss가 0이 아니라 3.871이다.
- `loss.backward()`가 forward가 남긴 그래프(`grad_fn`, `next_functions`)를 거꾸로 따라가 leaf의 `.grad`에 **더한다**는 것. backward를 두 번 부르면 RuntimeError, `retain_graph=True`면 gradient가 두 배다.
- 언어 모델의 loss는 입력을 한 칸 옮긴 정답의 cross-entropy이고 gradient가 (p − one_hot) / N이라는 것. Qwen3-0.6B의 HF loss 6.7548을 numpy로 다시 낸다.
- float32 AdamW 학습 한 step의 메모리: gradient는 weight 한 벌, AdamW 상태는 두 벌이라 weight의 4배(parameter당 16 byte)가 된다. Qwen3-0.6B를 24GB GPU 한 장에서 잰 기록으로 확인한다.

## 준비
- 앞 lesson: 06(parameter 수 596,049,920), 07(`lm_head.py`의 예제). `lm_loss.py`가 lesson 07의 예제를 그대로 가져다 쓴다.
- 실행 환경: [CPU]. 메모리 약 4GB(Qwen3-0.6B를 float32로 올린다). 실제 모델로 학습 한 step을 재는 것만 [GPU 24GB]이고, 그 결과는 `logs/`에 있어 GPU 없이 읽는다.
- 실제 모델 파일: Qwen3-0.6B. 없으면 그 테스트와 노트북 셀은 건너뛴다. 받기: `python ../real_model.py --download`

## 돌리기
```bash
cd tracks/01-llm-foundations/08-training-step
python run.py                      # 글의 예제: 첫 batch, zero_grad 유무, 계산 그래프, LM loss, GPU 기록
python run.py --lr 0.3             # learning rate만 바꿔 epoch 표를 다시
python run.py --model qwen3        # Qwen3-0.6B의 HF loss를 numpy로 다시
python real_step.py --model tiny   # 작은 Qwen3(무작위 weight)로 학습 한 step을 CPU에서 잰다
python real_step.py --model qwen3 --device cuda --out logs/<날짜>-qwen3-train-step-gpu.log   # [GPU 24GB]
python -m pytest
jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `train_step.py` `hand_step` | MSE의 gradient 2(pred − y)/N을 입력과 곱해 더하는 두 줄, step이 θ − lr·grad 한 줄이라는 것 |
| 2 | `train_step.py` `first_batch`, `train` | 다섯 줄이 놓인 자리, `zero_grad=False`일 때 바뀌는 곳 한 줄 |
| 3 | `autograd_graph.py` `walk`, `backward_order` | `next_functions`를 따라 내려가는 법, `AccumulateGrad.variable`로 parameter를 알아보는 법, hook으로 순서를 적는 법 |
| 4 | `lm_loss.py` `shift_for_next_token`, `cross_entropy`, `ce_grad` | 한 칸 밀기(token T개 → 문제 T−1개), log-softmax를 안정하게 쓰는 법, (p − one_hot)/N |
| 5 | `real_step.py` `one_step`, `timed` | 같은 다섯 줄에 시간과 메모리(gradient, AdamW 상태)를 재는 곳을 붙인 것 |
| 6 | `step_log.py` `parse`, `tests/test_real_step.py` | GPU 기록을 숫자로 읽어 "gradient = weight, AdamW = 2 × weight"를 확인하는 법 |

## 바꿔 보기
1. `--lr`: 0.05, 0.3, 0.5를 넣는다. epoch 10의 loss는 0.1일 때(0.180)보다 커질까 작아질까? 0.5에서는 무슨 일이 일어날까?
2. `train_step.BATCH`: 2에서 4로 바꾸면 epoch 하나에 step이 한 번이다. 200 epoch 뒤에도 (2, −1), 1에 닿을까? `zero_grad()`를 빼도 결과가 같을까?
3. `real_step.py`의 `LR`: 1e-5에서 1e-4로 바꿔 `--model tiny`를 돌린다. q_proj weight의 움직임은 몇이 될까? loss는 더 많이 내려갈까?

## 예상 결과
`python run.py`의 출력 일부.

```
== 1. 첫 batch 한 바퀴 (lr 0.1) ==
pred [0.5 0.5]  loss 3.2500  grad_fn ('AddmmBackward0', 'MseLossBackward0')
backward 뒤 weight.grad [-2.5  0.5]  bias.grad -2.0
step 뒤 weight [0.75 0.45]  bias 0.2000  zero_grad 뒤 None

== 2. zero_grad()를 빼면: epoch 1의 batch별 weight.grad ==
  있음: [-2.5, 0.5]  [-4.3, -2.45]
  없음: [-2.5, 0.5]  [-6.8, -1.95]

== 3. epoch마다 평균 loss (lr 0.1) ==
  epoch   1  있음 2.570625 w [1.18, 0.695] b 0.4450  없음 2.5706
  epoch  10  있음 0.180030 w [1.8385, -0.1852] b 0.4600  없음 2.0368
  epoch 100  있음 0.000020 w [2.001, -0.9927] b 0.9914  없음 0.6708
  epoch 200  있음 0.000000 w [2.0, -0.9999] b 0.9999  없음 3.8708

== 4. loss.grad_fn에서 next_functions 따라가기 ==
  MseLossBackward0
      AddmmBackward0
          AccumulateGrad(bias)
          None
          TBackward0
              AccumulateGrad(weight)
      None
  backward 순서: MseLossBackward0 -> AddmmBackward0 -> AccumulateGrad(bias) -> TBackward0 -> AccumulateGrad(weight)

== 6. GPU 기록: 날짜 2026-12-13, 장치 24GB GPU 한 장, Python 3.12.3, torch 2.14.0+cu130, transformers 5.22.0 ==
  parameter 596,049,920개, weight 2,273.8 MiB, token 42
  forward+loss 62.5 ms, backward 62.3 ms, step 154.8 ms, zero_grad 0.6 ms
  gradient 2,273.8 MiB, AdamW 4,547.5 MiB, 최대 11,395.5
  loss 3.9132 -> 2.5049
```

- 글의 숫자: 데이터 4행, batch 2개, 처음 값 weight [0.5, 0.5]와 bias 0. retain_graph로 두 번 backward하면 [−5.0, 1.0]과 −4.0. `no_grad` 안의 forward는 `grad_fn`이 None이다.
- 언어 모델 loss: lesson 07 예제의 정답 확률 0.624, 0.905, 0.848에서 loss 0.245, LM head만 한 step 옮기면 0.186. Qwen3 'The cat sat down'의 HF loss 6.7548과 numpy 6.7549(차이 9.5e-5).
- 작은 Qwen3 CPU 한 step: parameter 226,688개, loss 6.9070 → 6.9027. 시간은 장치마다 다르다.
- `python -m pytest`는 테스트 20개가 모두 통과한다(모델 파일이 없으면 1개는 건너뛴다).

## 더 읽기
- 블로그 글: 「학습 코드 한 바퀴: forward에서 optimizer.step()까지」 ([blog.dorae222.com](https://blog.dorae222.com))
- 블로그 글: 「loss.backward()를 부르면 무슨 일이 일어날까? (grad_fn과 계산 그래프)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Loshchilov and Hutter, "Decoupled Weight Decay Regularization", ICLR 2019: https://arxiv.org/abs/1711.05101
- Kingma and Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015: https://arxiv.org/abs/1412.6980
- PyTorch autograd 설명: https://docs.pytorch.org/docs/stable/notes/autograd.html
- labels를 한 칸 미는 loss(`ForCausalLMLoss`): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/loss/loss_utils.py#L53
- Qwen3 `ForCausalLM.forward`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L443
