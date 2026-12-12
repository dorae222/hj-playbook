# lesson 04 과제 답

## 과제 1
- A와 B가 1씩 먼저 받고 남은 8이 조각이 된다. ceil(20 / (10 − 2)) = **3**이고, C의 prompt는 **8, 8, 4**로 나뉜다.
- C와 D의 첫 token은 모두 **step 4**다. budget 8(둘 다 step 5)보다 한 step 빠르다. 대신 한 step의 최대가 8에서 **10** token으로 커진다. GPU에서는 decode 요청 A와 B의 가장 긴 token 간격이 그만큼 길어진다.
- 계산한 token의 합은 budget 8과 같은 **48**이다. budget은 일의 양이 아니라 일을 펴는 모양만 바꾼다.

## 과제 2
- `ValueError`가 난다. chunked prefill을 끄면 prompt는 한 step에 통째로 들어가야 한다. C의 prompt는 20 token인데 budget은 8이라 어느 step에도 들어갈 수 없다. 모형은 영영 끝나지 않는 대신 처음에 막는다.
- step 2에는 A와 B의 decode 2 token이 먼저 들어가므로 budget이 20 + 2 = **22** 이상이어야 C가 step 2에 들어간다. 이때 결과는 budget 24의 표와 같다.
- 실제 서버에서는 가장 긴 prompt가 `max_model_len`까지 올 수 있으므로, 자르지 않으려면 budget을 `max_model_len` 이상으로 두어야 한다. GPU 기록의 budget 8,192가 그렇다(`max_model_len` 8,192).

## 과제 3
- 20 + 0.05 × c ≤ 30에서 c ≤ **200** token이다.
- prompt 4,000 token은 ceil(4,000 / 200) = **20** step에 나뉜다. 조각이 든 step 하나가 30 ms라 TTFT는 20 × 30 = **600 ms**로 어림된다. 통째로 넣으면 20 + 0.05 × 4,000 = **220 ms**다.
- 가장 긴 ITL을 220 ms에서 30 ms로 줄이는 대가로 긴 prompt의 TTFT가 2.7배가 된다. 조각이 든 step마다 decode의 20 ms를 함께 치르기 때문이다. 이 맞바꿈을 없애려면 prefill과 decode를 다른 GPU로 나눈다(P/D 분리).

## 과제 4
- budget 512: 10 ms를 넘는 간격이 긴 prompt마다 **15개**, 합은 **279 ms, 279 ms**다. 긴 prompt의 TTFT는 297 ms, 298 ms로 합보다 18~19 ms 길다. 남은 몫은 10 ms보다 짧았던 첫 조각 앞뒤의 step과 요청이 오가는 시간이다.
- budget 8,192: 긴 간격이 긴 prompt마다 **1개**, 210 ms와 211 ms다. TTFT는 221 ms, 224 ms다.
- budget 512에서 조각은 모두 511 token인데 간격은 11.8 ms에서 25.9 ms로 는다. k번째 조각은 앞의 (k − 1) × 511 token의 KV를 다시 읽는다. ceil(7,680 / 511) = 16 조각 가운데 마지막 큰 조각(15번째)은 511 × 14 = 7,154 token을, 모형의 마지막 조각은 511 × 15 = **7,665 token**을 다시 읽는다. 다시 읽는 양이 조각마다 같은 만큼 늘므로 간격도 거의 직선으로 는다(노트북 Step 6의 기울기 약 1.1 ms).

| budget | 긴 간격 수(prompt 하나) | 간격 합 | 긴 prompt TTFT | 가장 긴 간격 |
|---|---|---|---|---|
| 512 | 15 | 279 ms | 297 ms | 26.4 ms |
| 8,192 | 1 | 210 ms | 221 ms | 211.4 ms |
