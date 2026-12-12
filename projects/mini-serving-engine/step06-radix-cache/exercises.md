# step06 과제

KV cache 자리는 30 token, page 크기는 1(SGLang 기본값)이다. system prompt S1~S8은 1001~1008, 요청 A, B, C, E는 글과 같다(A = S + 2 token, B = S + 6 token, C = 겹치지 않는 22 token, E = S + 3 token). 답은 `solutions/answers.md`에 있고, `uv run python -m solutions.check`로 코드가 같은 답을 내는지 확인한다.

## 과제 1. 요청 차례로 hit 예측하기

빈 tree에서 시작해 요청을 아래 차례로 하나씩 보낸다(앞 요청이 끝난 뒤 다음 요청이 온다). 요청마다의 hit과, 지우는 leaf가 있으면 무엇을 지우는지 먼저 손으로 답한다.

| 차례 |
|---|
| (a) A, B, E, C |
| (b) A, C, E |
| (c) C, A, B |

힌트: 지우기 후보는 잠기지 않은 leaf뿐이고, 가장 오래 쓰지 않은 것부터 통째로 지운다. 요청이 끝나면 그 요청의 token 전체가 tree에 들어간다.

## 과제 2. page 크기 4의 tree

KV cache 자리 32 token, page 크기 4인 엔진(`make_radix_core(32, page_size=4)`)에 A, B, E를 차례로 보낸다.

- 요청마다 찾는 길이의 상한, page로 내려 맞춘 길이, hit을 답한다.
- 세 요청이 끝난 뒤 tree 모양을 그린다. A1, A2와 B5, B6, E1~E3은 tree에 있을까?
- page 크기 1이었다면 tree 모양이 어떻게 달랐을까?

## 과제 3. hit을 식으로 구하기

길이 p token의 공통 prefix 뒤에 질문 q token이 붙은 요청이 둘 있다. 첫 요청이 끝나 tree에 남은 뒤 둘째 요청이 찾는 token 수를 p, q, page 크기 g로 적는다. q = 0은 같은 prompt를 그대로 다시 보낸 경우다.

- 식으로 prefix 341, 질문 20에서 page 1, 16, 64의 hit(341, 336, 320)을 다시 구한다.
- 앞 단계 vLLM의 식(block 크기 b)과 비교한다. 두 식이 같다면 341 token에서 hit이 갈리는 까닭은 무엇인가?
