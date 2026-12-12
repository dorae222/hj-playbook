# lesson 01 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. GPU의 연산만 두 배가 되면
대역폭은 H100 SXM 그대로(3,352 GB/s)이고 BF16 FLOPS만 두 배인 GPU가 있다고 하자.
- ridge는 몇 FLOP/byte가 될까? Qwen2.5-7B의 prefill이 compute-bound가 되는 prompt 길이(지금 344 token)는 어디로 갈까?
- prompt 512 token의 TTFT 하한은 6.81 ms에서 얼마로 줄까? 이때 시간을 정하는 쪽은 연산일까 읽기일까?
먼저 식으로 어림하고 `crossover_tokens`와 `prefill_cost`로 확인한다.

## 과제 2. batch를 키우면 decode도 compute-bound가 될까
요청 B개가 함께 decode하면 한 step에 weight는 한 번 읽고, FLOP과 KV 읽기는 요청 수만큼 는다.
- KV 읽기를 빼고 보면(문맥 0) Qwen2.5-7B·H100에서 decode가 compute-bound가 되는 batch 크기는 얼마일까? prefill의 경계 344 token과 왜 조금 다를까?
- 요청마다 문맥이 2,048 token이면 batch를 아무리 키워도 compute-bound가 되지 않는다. 요청 하나가 더하는 FLOP과 KV byte의 비로 설명한다.

## 과제 3. GPU 기록에서 실제 대역폭과 고정 비용 어림하기
`logs/l01-latency.jsonl`은 24GB GPU 한 장에서 Qwen3-0.6B로 잰 기록이다.
- prompt 16 token의 TPOT 중앙값으로 decode 한 step이 실제로 낸 대역폭(byte / 시간)을 구한다. GPU 최대 대역폭(936 GB/s)의 몇 %일까?
- 같은 prompt의 TTFT 중앙값에서 prefill 하한을 빼면 얼마가 남을까? 그 시간에는 무엇이 들어 있을까?
