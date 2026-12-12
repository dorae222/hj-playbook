# step02 과제 답

## 과제 1
| threshold | C 첫 token step | D 첫 token step |
|---|---|---|
| 1 | 10 | 3 |
| 2 | 5 | 2 |
| 3 | 4 | 1 |
| 4 | 3 | 2 |
| 5~10 | 2 | 3 |

- D가 C보다 먼저 첫 token을 내는 가장 큰 threshold는 4다. 5부터는 C가 step 1에 5개 이상, step 2에 나머지를 받아 threshold 0일 때와 같아진다.
- D가 가장 빠른 것은 threshold 3이다. step 1에 A1 B1 C3 D3으로 D가 prompt 3을 다 받는다. 그 대신 C는 step 4로 두 step 늦어진다.
- threshold 1이면 C가 step마다 1개씩만 받아 step 10에야 첫 token을 낸다. 상한은 긴 prompt를 늦추는 값이기도 하다.

## 과제 2
- chunked prefill을 끄면 waiting 맨 앞 요청이 원하는 수가 남은 budget 이하여야 들어간다. A, B가 먼저 2를 쓰므로 C(10)가 들어가려면 budget이 12 이상이어야 한다.
- D(3)까지 들어가려면 C 뒤에 3이 더 남아야 하므로 budget 15다. budget 12~14에서는 D가 남은 수(0~2)보다 커서 멈춘다.

## 과제 3
- decode 요청이 k개면 prompt는 step마다 2048 - k개를 받는다. 9 step 안에 끝나려면 9 × (2048 - k) ≥ 16,384, 곧 k ≤ 227이다.
- 그래서 k = 228부터 10 step이 된다. `max_num_seqs` 256(2048 구간의 기본값) 안에 드는 수라 실제 서버에서도 생길 수 있다.
