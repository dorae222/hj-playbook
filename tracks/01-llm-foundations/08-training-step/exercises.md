# 08 과제

답은 `solutions/answers.md`에, 확인하는 코드는 `solutions/check.py`에 있다(`python solutions/check.py`).

## 과제 1. learning rate를 키우면
글의 예제(lr 0.1)에서 lr만 0.3, 0.5로 바꿔 `python run.py --lr 0.3`처럼 돌린다. epoch 1, 10, 50의 평균 loss는 어떻게 될까?
lr을 0.01씩 올려 보면 200 epoch 뒤 loss가 터지기(처음보다 커지기) 시작하는 값은 어디일까?

## 과제 2. gradient accumulation
`zero_grad()`를 빼면 gradient가 더해져 학습이 망가졌다. 같은 "더해짐"을 일부러 쓰는 것이 gradient accumulation이다.
weight [0.5, 0.5], bias 0에서 batch 1(행 0, 1)과 batch 2(행 2, 3)의 gradient를 step 없이 더하고 2로 나누면,
데이터 4행을 한 batch로 넣었을 때의 gradient와 같을까? 손으로 값을 내고 확인한다.
글의 "zero_grad 없음"과는 무엇이 다를까?

## 과제 3. float32 AdamW 학습의 메모리
GPU 기록(logs/)에서 weight, gradient, AdamW 상태를 더하면 몇 MiB일까? parameter 하나에 몇 byte가 드는지로 바꿔 본다.
최대 할당 11,395.5 MiB와의 차이는 무엇이 차지할까? 단계마다의 GPU 할당에서 activation 크기를 먼저 뽑아 본다.
같은 방식(float32 weight, float32 AdamW)이면 24 GiB에 activation을 빼고 parameter가 몇 개까지 들어갈까?
