# lesson 03 과제

답은 `solutions/answers.md`에 있고, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. 자리를 하나 늘리면
글의 요청 넷을 `max_num_seqs` 4, budget 8로 돌린다.
- continuous batching에서 D는 아직 기다릴까? 기다린 step의 합은 얼마이고, 그 step은 누구의 것일까?
- 남은 기다림을 없애려면 무엇을 늘려야 할까? 자리일까, budget일까?
- static batching은 자리를 늘리면 나아질까? step 1에 batch를 짤 때 도착해 있던 요청이 몇 개인지 본다.

`run_continuous`, `run_static`을 부르거나 `uv run python run.py --max-num-seqs 4 --budget 8`로 표를 본다.

## 과제 2. 긴 prompt 요청이 끼어들면
글의 요청 넷에 요청 E(step 2 도착, prompt 20 token, 생성 3 token)를 더해 `max_num_seqs` 3, budget 8로 돌린다.
- E의 prompt는 step마다 몇 token씩 나뉘어 들어갈까? E의 첫 token은 몇 step에 나올까?
- D의 첫 token은 E가 없을 때(step 4)보다 얼마나 늦어질까? D를 막는 것이 budget인지 자리인지 step 표의 waiting 열로 가린다.
- 이 모습이 lesson 04(chunked prefill)의 어떤 질문으로 이어지는지 적는다.

## 과제 3. Triton의 batch를 2로 줄이면
글의 dynamic batching 예(요청 0, 1, 2, 3 ms 도착, 실행 4 + 1·n ms)에서 `max_batch_size`를 2로 줄인다.
- `max_queue_delay` 0과 1 ms에서 batch는 각각 어떻게 묶일까?
- delay 1 ms가 실행 횟수를 줄이는 까닭을 도착 시각으로 설명한다.

## 과제 4. GPU 기록에서 처리량 어림하기
`logs/l03-seqs{1,8}.jsonl`은 같은 요청 64개(prompt 256, 출력 128 token)를 한꺼번에 보낸 기록이다.
- 기다리는 요청이 늘 있으면 처리량은 "자리 수 / 요청 하나가 자리를 차지하는 시간"으로 어림할 수 있다. 자리를 차지하는 시간은 TPOT 중앙값 × decode step 수(127)로 잡는다.
- `max_num_seqs` 1과 8에서 이 어림을 기록의 req/s와 비교한다.
- `max_num_seqs` 64에서는 왜 이 어림이 맞지 않을까? 요청 수와 자리 수를 비교한다.
