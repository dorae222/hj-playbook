# step06 과제 답

## 과제 1

| 차례 | 요청별 hit | 지운 leaf |
|---|---|---|
| (a) A, B, E, C | A 0, B 8, E 8, C 0 | C가 올 때 [A1 A2], [B1~B6], [E1 E2 E3] |
| (b) A, C, E | A 0, C 0, E 0 | C가 올 때 [S1~A2], E가 올 때 [C1~C22] |
| (c) C, A, B | C 0, A 0, B 8 | A가 올 때 [C1~C22] |

- (a) A, B, E가 끝나면 tree는 [S1~S8] 아래 leaf 셋(2, 6, 3 token)이고 빈자리는 11이다. C(22 token)는 11 token이 모자라 세 leaf를 오래된 차례로 모두 지운다. 그러면 [S1~S8]이 leaf가 되지만 모자란 만큼은 이미 비었으므로 남는다.
- (b) A가 끝난 tree는 [S1~A2] node 하나다. C를 위해 2 token만 모자라도 10 token이 통째로 지워진다. 그 뒤의 E는 system prompt를 찾지 못해 hit 0이다. E가 C보다 먼저 왔다면 8이었다.
- (c) C가 끝난 뒤 A(10 token)는 빈자리 8에 2 token이 모자라 C의 22 token을 통째로 지운다. B는 A가 남긴 [S1~A2]를 나눠 8 token을 hit한다.

## 과제 2

| 요청 | token | 상한 | page로 내린 길이 | hit |
|---|---|---|---|---|
| A | 10 | 9 | 8 | 0 |
| B | 14 | 13 | 12 | 8 |
| E | 11 | 10 | 8 | 8 |

세 요청이 끝난 뒤의 tree:

```
[S1~S8] 8 token
  [B1~B4] 4 token, leaf
```

- tree에는 page를 꽉 채운 token만 들어간다. A는 10 token 가운데 8개(page 둘)만 넣고, A1, A2가 든 마지막 page는 빈자리로 돌려준다. 그래서 A가 끝난 tree는 [S1~S8] 하나다.
- B는 14 token 가운데 12개를 넣는다. [S1~S8]은 이미 있으므로 [B1~B4]만 새 leaf가 되고 B5, B6은 들어가지 않는다. 나눌 node도 없었다.
- E는 상한 10을 8로 내려 [S1~S8]을 찾는다. 넣을 때도 8 token뿐이라 tree가 바뀌지 않는다.
- page 크기 1이었다면 [S1~S8] 아래에 [A1 A2], [B1~B6], [E1 E2 E3] 세 leaf가 달린다.

## 과제 3

hit = floor(min(p, p + q - 1) / g) * g

- p + q - 1은 찾는 길이의 상한이다. 그 길이와 공통 prefix 가운데 짧은 쪽을 page 크기의 배수로 내린다.
- prefix 341, 질문 20: min(341, 360) = 341. page 1이면 341, page 16이면 floor(341 / 16) * 16 = 336, page 64면 320이다.
- 앞 단계 vLLM의 식에서 block 크기 b를 page 크기 g로 바꾸면 같은 식이다. 같은 길이로 자르면 hit도 같다. 341 token에서 갈리는 것은 기본값이 달라서다. vLLM은 block 64, SGLang은 page 1을 쓴다.

`solutions/check.py`는 g = 1, 4, 16, 64, p = 1~99, q = 0~12의 모든 조합에서 이 식과 실제 `RadixKVCacheManager`가 낸 hit이 같은지 본다.
