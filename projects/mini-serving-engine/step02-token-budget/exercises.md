# step02 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. threshold로 순서 바꾸기
글의 예제(budget 8)에서 `long_prefill_token_threshold`를 1부터 10까지 바꿔 C와 D의 첫 token step을 표로 만들어 보라.
D가 C보다 먼저 첫 token을 내는 가장 큰 threshold는 얼마일까? D의 첫 token이 가장 빠른 threshold는 얼마이고, 그때 C는 얼마나 늦어질까?

## 과제 2. chunked prefill을 끈 채 budget 키우기
chunked prefill을 끄고 budget을 키워 가면, step 1에 C가 처음 들어가는 budget과 D까지 들어가는 budget은 각각 얼마일까?
그 수를 `min(…)` 규칙과 "통째로 들어가지 않으면 멈춘다"는 규칙으로 먼저 계산하고 코드로 확인한다.

## 과제 3. decode 요청이 몇 개면 한 step이 더 걸릴까
budget 2048에서 16,384 token prompt는 혼자면 8 step, decode 요청 100개와 함께면 9 step이다.
decode 요청이 몇 개부터 10 step이 될까? 식으로 먼저 구하고 `long_prompt_chunks`로 확인한다. 그 수는 `max_num_seqs` 256 안에 들까?
