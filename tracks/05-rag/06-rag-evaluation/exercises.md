# 06-rag-evaluation 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(lesson 폴더에서 `python -m solutions.check`).

## 과제 1. 단어 겹침 judge의 문턱을 올리면
ARES 글의 단어 겹침 judge는 cosine이 0보다 크면 "관련 있음"이라고 한다. 그래서 strong negative를 9개 중 2개만 맞힌다.
문턱을 0에서 $\theta$로 올리면 strong negative를 더 맞힐 수 있다. 정답 짝 6개를 하나도 놓치지 않으면서 고를 수 있는 $\theta$의 범위는 어디까지이고, 그때 strong negative는 몇 개까지 맞힐까?
`ares_toy.judge_pairs()`의 점수를 정렬해 보고, 남은 strong negative가 왜 남는지 t3의 짝으로 설명해 본다.

## 과제 2. critique weight를 줄이면
Self-RAG 글의 예제에서 점수 f는 y1 1.295, y2 2.812, y3 1.675로 y2를 고른다.
1. y1의 segment 확률 $p(y)$를 0.62에서 1.0으로 올리면 y1이 y2를 이길까?
2. critique weight 셋(1.0, 1.0, 0.5)에 같은 수 $w$를 곱해 줄인다. $w$가 얼마보다 작아지면 y1을 고르게 될까? 식으로 먼저 구하고 `selfrag_toy.pick(weights=...)`로 확인한다.

## 과제 3. 사람 라벨을 몇 개 달아야 할까
SciFact 실험은 dev claim 188개 가운데 50개에 사람이 라벨을 달았다고 보고, judge 점수를 PPI로 보정했다.
`judge_scifact.system_rows(..., human_labels=n)`으로 $n$을 20, 50, 100, 150으로 바꾸면 weak+strong judge의 95% 구간 폭은 어떻게 변할까?
같은 $n$개의 사람 라벨 평균만으로 낸 구간(judge 없이)과 폭을 비교해 본다. judge를 쓰는 편이 늘 좁을까?
