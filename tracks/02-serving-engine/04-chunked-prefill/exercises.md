# lesson 04 과제

답은 `solutions/answers.md`에 있고, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. budget 10
글의 요청 넷을 budget 10으로 돌린다.
- C의 prompt는 어떻게 나뉠까? 식 ceil(L / (B − n))으로 먼저 센다.
- C와 D의 첫 token은 몇 step에 나올까? budget 8과 견주어 무엇을 얻고 무엇을 내주는지 적는다.
- 계산한 token의 합은 budget 8과 같을까?

`uv run python run.py --budgets 10 --sweep 9 10 11`로 표를 본다.

## 과제 2. chunked prefill을 끄면
`simulate(POST_REQS, 8, chunked=False)`를 돌려 본다.
- 무슨 일이 생길까? 왜 그런지 C의 prompt 길이와 budget으로 설명한다.
- 끈 채로 C를 step 2에 넣으려면 budget이 얼마 이상이어야 할까?

## 과제 3. 가장 긴 ITL을 30 ms 아래로
P/D 분리 글의 가정(decode step 20 ms, prompt token당 0.05 ms)에서, decode 요청 옆에 prompt 4,000 token이 끼어든다.
- 가장 긴 ITL을 30 ms 이하로 두려면 조각을 몇 token 이하로 잘라야 할까?
- 그 조각 크기로 prompt 4,000 token은 몇 step에 나뉠까? 조각이 든 step의 시간을 모두 더해 긴 prompt의 TTFT를 어림하고, 통째로 넣을 때(220 ms)와 견준다.

## 과제 4. GPU 기록 읽기
`logs/l04-budget512.jsonl`과 `logs/l04-budget8192.jsonl`에서 decode 요청의 token 시각(`chunk_ms`)을 간격으로 바꾼다(`token_gaps_ms`).
- 10 ms를 넘는 간격을 긴 prompt마다 묶어 개수와 합을 센다. 그 합을 긴 prompt의 TTFT와 견준다.
- budget 512에서 긴 간격이 조각마다 길어지는 까닭을 `attention_work`의 다시 읽는 KV로 설명한다. 7,680 token prompt를 511 token씩 나누면 마지막 큰 조각은 앞의 KV를 몇 token 다시 읽을까?
