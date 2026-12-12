# step01 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. step 수를 식으로
prompt 길이 P, 출력 token 수 M, token budget B일 때 요청 하나가 끝날 때까지 도는 step 수를 식으로 써 보라.
식으로 P=5000, M=10, B=2048일 때의 step 수를 예측하고 `trace_single_request`로 확인한다.

## 과제 2. budget 1
budget을 1로 두면 글의 예제(prompt 5 token, max_tokens 3)는 몇 step이 걸리고 첫 token은 몇 번째 step에 나올까?
그때 step마다 hidden states의 shape은 무엇일까?

## 과제 3. prompt id는 왜 한 번만 보내도 되나
둘째 step부터 scheduler는 prompt token id를 보내지 않는다. 그래도 model runner가 위치 5의 입력 token id를 아는 까닭을
`ModelRunner.sample_tokens`와 `CachedRequestState`에서 찾아 한두 문장으로 설명하라.
