# 03. Hybrid Search: BM25와 dense의 순위를 한 줄로 세우기

## 배우는 것
- RRF가 점수를 버리고 순위만 더하는 식 1/(k + 순위)와, k가 순위 사이의 차이를 얼마나 누르는지. 글의 예제에서 BM25 4위·Dense 1위인 D4가 RRF로 2위가 되고, k = 60에서는 5위의 값이 1위의 94%다.
- min-max로 두 점수를 0~1에 맞춰 섞는 가중 합과, 1위가 바뀌는 alpha(글의 예제 0.7496)를 구하는 법.
- 두 순위를 합친 결과가 나은 쪽 하나보다 낮을 수 있다는 것. 글의 예제에서 RRF 0.89 < Dense 0.92이고, SciFact에서도 RRF(k = 60)의 nDCG@10 0.7082가 bge-small 하나(0.7127)보다 낮다. 대신 recall@100은 0.9417에서 0.965로 오른다.
- k와 alpha는 채점할 데이터가 아닌 데이터로 골라야 한다는 것. SciFact train(질문 809개)에서 고르고 dev(300개)로 채점한다.
- reranker가 받은 후보 안에서만 순서를 바꾸므로 2단계의 상한은 1단계의 recall이 정한다는 것. SciFact dev에서 후보 100개를 완벽하게 다시 놓아도 nDCG@10은 BM25 0.8878, RRF 0.9654를 넘지 못한다.

## 준비
- 앞 lesson: `01-bm25`(BM25 index와 SciFact), `02-dense-similarity`(bge-small 벡터와 캐시).
- 실행 환경: [CPU]. 02에서 만든 문서 벡터 캐시를 다시 쓰고, train 질문 809개만 새로 벡터로 바꾼다(CPU로 수십 초). `run.py scifact` 전체는 CPU로 약 15초다.
- 파일
  - `hybrid.py`: RRF 점수, run 여러 개를 RRF로 합치기, min-max, 가중 합, 1위가 바뀌는 alpha.
  - `hybrid_toy.py`: 글의 문서 5개 예제(단어 빈도 표, 4차원 벡터, 관련도)와 다섯 방식의 순서, 완벽한 reranker 흉내.
  - `hybrid_scifact.py`: SciFact train과 dev의 두 점수 행렬, k·alpha 훑기, 고른 값으로 채점, reranker 상한.
  - `run.py`: 명령줄 실행.

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/05-rag/03-hybrid-search
uv run --group rag python run.py toy          # 문서 5개: 점수 표, RRF, nDCG@3, 후보 3개·4개 다시 놓기
uv run --group rag python run.py alpha        # 문서 5개: alpha별 순서와 교차점
uv run --group rag python run.py scifact      # train으로 고르고 dev 채점 -> results/hybrid_*.csv
uv run --group rag pytest                     # 글의 숫자를 지키는 테스트
uv run --group rag python -m solutions.check  # 과제 답 확인
uv run --group rag jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `hybrid.py` `rrf_scores` | 목록마다 1/(k + 순위)를 더하고, 목록에 없는 문서는 그 항을 받지 않는 곳 |
| 2 | `hybrid.py` `minmax`, `weighted_sum` | 0과 1의 기준이 넘겨받은 점수 전체라는 것 |
| 3 | `hybrid.py` `crossover_alpha` | 두 문서의 직선이 만나는 alpha를 푸는 한 줄 |
| 4 | `hybrid_toy.py` `orders`, `rerank_oracle` | 글의 다섯 방식과, 상위 n개만 관련도 순으로 다시 놓는 흉내 |
| 5 | `hybrid_scifact.py` `rrf_run`, `top_minmax`, `weighted_run` | 각자의 상위 100개만 합치는 RRF와, 문서 전체 / 상위 100개 안의 min-max |
| 6 | `hybrid_scifact.py` `sweep`, `best_param` | train에서 고르고 dev에서 채점하는 차례 |
| 7 | `hybrid_scifact.py` `oracle_ndcg`, `ceiling_rows` | 후보 수에 따른 reranker 상한 |

## 바꿔 보기
1. `hybrid_toy.REL`에서 D2와 D3의 관련도를 바꾸면 RRF와 가중 합 가운데 어느 쪽이 1.00이 될까(`exercises.md` 과제 1)?
2. `hybrid_scifact.RRF_KS`에 0.5, 1000을 더한다. k가 아주 크면 RRF는 무엇과 비슷해질까? 힌트: 1/(k + r)은 k가 크면 거의 1/k - r/k²이다.
3. `hybrid_scifact.DEPTH`를 100에서 20으로 줄이면 RRF와 "상위 안" min-max의 recall@100은 어떻게 될까? 합친 목록은 최대 40개다.

## 예상 결과
`run.py toy`의 아래 표(글의 nDCG@3 표와 reranking 흉내 표).

```
방식      순서            nDCG@3  Recall@3  후보3개 다시  후보4개 다시
TF-IDF   D2 D1 D3 D4 D5  0.61    0.67      0.76        1.00
BM25     D1 D3 D2 D4 D5  0.74    0.67      0.76        1.00
Dense    D4 D1 D2 D3 D5  0.92    1.00      1.00        1.00
RRF      D1 D4 D3 D2 D5  0.89    0.67      0.89        1.00
가중 합     D1 D4 D2 D3 D5  1.00    1.00      1.00        1.00
```

- `run.py toy`의 위 표: RRF 점수 D1 0.0325, D2 0.0317, D3 0.0318, D4 0.0320, D5 0.0308. k = 1이면 D1/D4 비율이 1.016에서 1.190으로 벌어진다.
- `run.py alpha`: alpha 0.5까지 D1이 1위, 0.75부터 D4가 1위. D1과 D4가 뒤집히는 alpha 0.7496, D2와 D3은 0.648.
- `run.py scifact`의 dev 요약(`results/hybrid_scifact.csv`)

| 방식 | nDCG@10 | recall@10 | recall@100 |
|---|---|---|---|
| BM25 | 0.6605 | 0.7876 | 0.8859 |
| bge-small cosine | 0.7127 | 0.8362 | 0.9417 |
| RRF k=60 | 0.7082 | 0.8206 | 0.9650 |
| RRF k=5 (train에서 고름) | 0.7239 | 0.8556 | 0.9650 |
| min-max 문서 전체, alpha 0.9 (train) | 0.7252 | 0.8446 | 0.9617 |
| min-max 상위 100개 안, alpha 0.7 (train) | 0.7305 | 0.8546 | 0.9683 |

- dev에서 바로 고르면 더 높아 보인다: 문서 전체 min-max는 alpha 0.8에서 0.7384, RRF는 k = 1에서 0.7273(`results/hybrid_sweep.csv`).
- 상위 100개에 정답이 하나도 없는 dev 질문은 BM25 32개, bge-small 17개, 둘 다 8개다.
- `results/hybrid_ceiling.csv`: 후보 10, 20, 50, 100개를 완벽하게 다시 놓은 nDCG@10. RRF k=60은 0.8244, 0.8827, 0.9483, 0.9654다.
- `pytest`는 이 폴더의 테스트 21개가 모두 통과한다.

## 더 읽기
- 블로그 글: 「Hybrid Search를 문서 5개로 계산해 보기: BM25, Dense, RRF, Reranking」 ([blog.dorae222.com](https://blog.dorae222.com))
- 같이 읽을 글: 「하이브리드 검색 - 키워드+벡터·RRF 재순위」(PostgreSQL에서 RRF를 SQL로 짜는 편), 「DPR의 BERT dual encoder와 in-batch negative 학습」 ([blog.dorae222.com](https://blog.dorae222.com))
- Cormack, Clarke, Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods", SIGIR 2009: https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
- Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models", NeurIPS 2021 Datasets and Benchmarks(BM25+CE, Table 3 지연 시간): https://arxiv.org/abs/2104.08663
- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering", EMNLP 2020(BM25 + λ·sim, λ = 1.1): https://arxiv.org/abs/2004.04906
- Elasticsearch 문서
  - Reciprocal rank fusion(`rank_constant` 60): https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion
  - Linear retriever(minmax normalizer): https://www.elastic.co/docs/reference/elasticsearch/rest-apis/retrievers/linear-retriever
- Qdrant 문서, Hybrid Queries(k 기본값 2, 순위를 0부터): https://qdrant.tech/documentation/search/hybrid-queries/
- Weaviate 문서, Hybrid search(alpha 1이면 벡터만): https://docs.weaviate.io/weaviate/search/hybrid
