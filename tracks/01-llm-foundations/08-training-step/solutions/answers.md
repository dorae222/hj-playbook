# 08 과제 답

## 과제 1
| lr | epoch 1 | epoch 10 | epoch 50 |
|---|---|---|---|
| 0.1 (글) | 2.5706 | 0.1800 | 0.0026 |
| 0.3 | 1.7106 | 0.0115 | 0.0000 |
| 0.5 | 2.0156 | 10.4909 | 약 2.3 × 10^8 |

lr 0.3은 0.1보다 빨리 내려간다. lr 0.5는 한 번에 너무 멀리 움직여 골짜기 건너편으로 넘어가고, 넘어갈 때마다 더 높은 곳에 닿아 loss가 커진다.
0.01씩 올려 보면 0.46까지는 200 epoch 뒤 loss가 처음(1.86)보다 작고(0.46에서 0.597), 0.47부터 10^9을 넘게 터진다.
경계는 데이터마다 다르다. 큰 모델에서 lr을 작게 시작해 warmup으로 올리는 이유가 이것이다.

## 과제 2
같다. weight [0.5, 0.5], bias 0에서
- batch 1: weight.grad [−2.5, 0.5], bias.grad −2.0
- batch 2: weight.grad [−6.0, −3.5], bias.grad −3.5
- 더하고 2로 나눔: [−4.25, −1.5], −2.75
- 4행을 한 batch로: [−4.25, −1.5], −2.75

MSE는 행마다의 평균이므로 같은 크기의 batch 둘의 gradient 평균은 합친 batch의 gradient와 같다.
글의 "zero_grad 없음"은 batch 1 뒤에 **step을 한 뒤** 다음 gradient를 더했다. 두 gradient가 서로 다른 weight에서 나왔고, 나누지도 않았고, 다음 batch에서도 계속 쌓인다.
gradient accumulation은 `accum`번 backward한 뒤에만 step과 zero_grad를 하고, loss를 `accum`으로 나눠 평균을 맞춘다.

## 과제 3
weight 2,273.8 + gradient 2,273.8 + AdamW 4,547.5 = 9,095.1 MiB다(기록의 값을 더한 것, 반올림 차 0.1).
parameter 하나에 4 + 4 + 8 = 16 byte이고, 596,049,920 × 16 = 9,536,798,720 byte = 9,095.0 MiB와 맞는다.
최대 할당 11,395.5 MiB와의 차이 약 2,300 MiB는 activation이 아니다. forward 뒤 할당 2,453.4에서 weight를 빼면 activation은 179.6 MiB뿐이다(token 42개).
최대 할당은 step 도중에 나온다. step 뒤 할당 9,121.3에 weight 한 벌 2,273.8을 더하면 11,395.1로 최대 할당과 0.4 MiB 차이다. AdamW가 계산하는 동안 parameter 크기의 중간값(제곱근을 씌운 exp_avg_sq 같은 것)을 한 벌 더 만들었다가 버리는 것으로 보인다.
문장이 길어지거나 batch가 커지면 activation이 이 2,300 MiB보다 커질 수 있다.
24 GiB = 25,769,803,776 byte ÷ 16 = 약 16.1억 개다. activation과 step 중의 임시 버퍼가 들어갈 자리를 남기면 이보다 작다(위 기록대로 임시 버퍼가 weight 한 벌이면 20 byte로 약 12.9억 개). 그래서 큰 모델은 bfloat16 weight, 8-bit optimizer, LoRA처럼 이 16 byte를 줄이는 방법을 쓴다.
