# 07-graphrag-raptor 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(lesson 폴더에서 `python -m solutions.check`).

## 과제 1. 예산을 바꾸면
RAPTOR 글의 예제는 줄거리 질문에 300 token을 주고, chunk만 검색이 사건 3개, collapsed tree가 사건 6개를 담는다고 보였다.
1. 예산을 100, 200, 400으로 바꾸면 줄거리 질문에서 두 방법이 담는 사건 수는 각각 몇 개일까? 예산 100에서 collapsed tree가 r을 고르지 못하는 까닭은 무엇일까?
2. chunk만 검색으로 여섯 사건을 모두 담으려면 예산이 얼마여야 할까?
3. 마법 질문에 예산 400을 주면 collapsed tree는 c3, s2, c4를 고른다. 노드가 셋인데 사건은 몇 개일까? 왜 그럴까?

`raptor_toy.flat(tree, q, budget)`, `raptor_toy.collapsed(tree, q, budget)`로 확인한다.

## 과제 2. Leiden의 resolution을 바꾸면
GraphRAG 글의 예제 graph는 기본 설정(resolution 1.0)으로 community 3개로 나뉜다.
`graph_toy.community_groups(weights, resolution)`로 resolution을 0.25와 2.0으로 바꾸면 community는 몇 개가 될까? 세 경우의 modularity(resolution 1로 잰 값)는 어떻게 다를까?
community가 6개가 되면 전체 질문의 map 단계가 읽는 요약과 reduce가 할 일은 어떻게 달라질지 생각해 본다.

## 과제 3. 묶음 크기를 바꾸면
SciFact 실험은 초록마다 문장 3개에 묶음 하나꼴로 묶었다(`raptor_scifact.SENTS_PER_CLUSTER = 3`).
이 값을 2와 5로 바꾸면 1,500자 예산에서 "묶음만"과 "문장+묶음" index의 evidence_hit는 어떻게 변할까?
묶음이 커질수록 "묶음만"이 낮아지는 까닭을 paste_budget이 글자를 세는 방법으로 설명해 본다.
