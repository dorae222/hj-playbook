# 04-reranker 과제 답

확인 코드: lesson 폴더에서 `python -m solutions.check`.

## 과제 1. 답이 아닌 문서 B를 C보다 위로 올리려면

점수는 $\text{sigmoid}(z_{yes} - z_{no})$라서 두 logit의 차이로만 정해진다. C의 차이는 1.0 - 0.0 = 1.0이고 점수는 0.731이다.
B의 no logit이 1.5이므로 yes logit이 1.5 + 1.0 = **2.5**면 차이가 1.0으로 같아져 B도 0.731이 된다. 2.5보다 크면 B가 C를 넘는다.

| B의 yes logit | B 점수 | reranker 순위 |
|---|---|---|
| -1.0(글의 값) | 0.076 | A > C > B > D |
| 2.5 | 0.731 | C와 같은 점수 |
| 2.6 | 0.750 | A > B > C > D |

cosine 순위는 A > C > B > D 그대로다. 두 벡터의 각도는 reranker의 logit과 상관없이 정해지기 때문이다.
reranker를 붙이면 최종 순서는 reranker가 정한다. 그래서 reranker가 틀리면(과제 3의 MiniLM처럼) 앞 단계가 잘 놓은 순서도 바뀐다.

## 과제 2. temperature를 바꾸면 오답을 얼마나 밀어낼까

| temperature | 맞힌 행 | "짖는 강아지"-강아지 클립 | 평균 loss |
|---|---|---|---|
| 1.0 | 4/4 | -0.25 | 0.585 |
| 0.1(글) | 4/4 | 0.32 | 0.002 |
| 0.02 | 4/4 | 0.51 | 0.000 |

temperature가 클수록 false negative를 더 멀리 밀어냈다.

- temperature 1.0에서는 softmax가 완만해서, 짝이 1위가 된 뒤에도 짝의 확률이 1에 가까워지지 않는다. loss가 0.585에 머물고 gradient가 계속 남아 모든 오답을 계속 민다. 강아지 클립의 cosine은 음수까지 내려간다.
- temperature 0.02에서는 짝이 조금만 앞서도 확률이 거의 1이 되어 loss가 0이 된다. gradient가 사라져서, 이미 짝보다 낮아진 오답은 더 밀지 않는다. 강아지 클립은 0.51에 남는다.

작은 temperature는 짝보다 가까운 오답(hard negative)에만 힘을 쓰고, 이미 진 오답은 내버려 둔다. 그래서 false negative가 덜 망가진다.
다만 이 예제는 batch가 넷뿐이다. 실제 학습은 batch가 수천이고, 그만큼 짝보다 가까운 오답이 많아 작은 temperature에서도 밀어내는 힘이 크다.

## 과제 3. reranker를 다 믿지 말고 앞 단계와 섞으면

상위 100개 안에서 앞 단계 순위와 MiniLM 순위를 RRF(k = 60)로 섞었다(SciFact dev nDCG@10).

| 앞 단계 | 그대로 | MiniLM만 | RRF로 섞음 |
|---|---|---|---|
| BM25 | 0.6605 | 0.6782 | 0.6819 |
| bge-small cosine | 0.7127 | 0.6944 | 0.7153 |
| min-max top alpha=0.7 | 0.7305 | 0.6896 | 0.7265 |

- MiniLM이 점수를 내린 두 경우, 섞으면 잃은 것을 거의 되찾는다. bge-small은 앞 단계보다 조금 오르고(0.7153), hybrid는 아직 조금 낮다(0.7265).
- BM25에서는 MiniLM만 쓴 것보다도 조금 높다. 두 순위가 서로 다른 실수를 하면 RRF가 그 실수를 덜어 준다(03에서 본 것과 같은 이유).

섞는 것은 reranker가 데이터의 영역에 맞지 않을 때 손해를 줄이는 안전장치다. 그러나 강한 앞 단계(hybrid)를 넘지는 못했다.
넘으려면 영역에 맞는 reranker가 필요하다. 과제 설명(instruction)을 함께 읽는 Qwen3-Reranker-0.6B는 같은 후보를 0.7830까지 올렸다(`results/qwen3_reranker_depth.csv`).
