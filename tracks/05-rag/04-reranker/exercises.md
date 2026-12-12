# 04-reranker 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(lesson 폴더에서 `python -m solutions.check`).

## 과제 1. 답이 아닌 문서 B를 C보다 위로 올리려면
Qwen3 글의 예제에서 문서 B("충전기 고르는 법")의 logit은 yes -1.0, no +1.5이고 점수는 0.076이다.
no logit을 그대로 두고 yes logit만 올린다면, 몇보다 커야 C(0.731)를 넘을까? 먼저 식 $\text{sigmoid}(z_{yes} - z_{no})$에서 짐작한다.
그때 cosine 순위(A > C > B > D)와 reranker 순위는 어떻게 달라질까?

## 과제 2. temperature를 바꾸면 오답을 얼마나 밀어낼까
멀티모달 글의 예제를 temperature 1.0, 0.1(글의 값), 0.02로 각각 InfoNCE 200 step 학습한다.
세 경우 모두 네 행이 짝을 맞히는지, 그리고 "짖는 강아지"와 강아지 클립(false negative)의 cosine이 얼마가 되는지 본다.
temperature가 작을수록 오답을 더 세게 밀어낼 것 같지만, 결과는 그렇지 않다. 왜일까?

## 과제 3. reranker를 다 믿지 말고 앞 단계와 섞으면
SciFact에서 MiniLM은 BM25 순위를 올리지만 bge-small과 hybrid 순위는 내렸다.
앞 단계의 상위 100개 순위와 MiniLM이 다시 매긴 순위를 RRF(k = 60)로 섞으면, 세 앞 단계의 nDCG@10은 어떻게 될까?
앞 단계 그대로, MiniLM만, RRF로 섞은 것을 나란히 놓고, 섞는 것이 언제 도움이 되는지 말해 본다.
(`python run.py scifact`를 한 번 돌려 `.data/cache/`에 MiniLM 점수가 있어야 한다.)
