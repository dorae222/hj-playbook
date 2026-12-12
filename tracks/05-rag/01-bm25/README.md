# 01. BM25: 단어로 찾는 검색은 무엇을 셀까

## 배우는 것
- BM25 점수는 질문 단어마다 idf x 빈도 부분을 더한 것이라는 것. 빈도 부분은 아무리 커도 k1 + 1(기본 2.2)을 넘지 못하고, 평균보다 긴 문서에서 작아진다.
- idf는 Lucene 식 ln(1 + (N - df + 0.5) / (df + 0.5))을 쓴다는 것. 1을 더하지 않는 원래 식은 절반 넘는 문서에 나온 단어에 음수를 준다.
- 글의 문서 다섯 개에서 TF-IDF는 긴 D2(2.20)를, BM25는 질문 단어를 고루 가진 짧은 D1(2.06)을 1위로 올린다는 것. b를 0으로 하면 D2가 2위로 올라온다.
- 실제 규모(Wikipedia passage 21,015,324개)에서는 idf가 점수를 정한다는 것. df 10인 단어의 idf는 14.51로 절반에 나온 단어의 20.9배다.
- SciFact(초록 5,183개, 질문 300개)에서 같은 코드의 nDCG@10은 0.6605, recall@100은 0.8859라는 것. 300개 중 32개 질문은 정답 문서와 겹치는 단어가 없어 100위 안에서도 찾지 못한다.

## 준비
- 앞 lesson: 없음. 이 트랙의 첫 lesson이다.
- 실행 환경: [CPU]. 트랙 README의 "실행 방법"대로 `rag` 그룹을 설치한다.
- SciFact는 처음 쓸 때 트랙 폴더의 `.data/`에 받는다(3.1MB, claim CC BY 4.0, 초록 ODC-By 1.0). 저장소에는 넣지 않는다.
- 파일
  - `bm25.py`: 단어 나누기, idf 두 가지, 길이 보정, `BM25Index`(inverted index와 점수), 비교용 TF-IDF.
  - `bm25_toy.py`: 글의 문서 다섯 개(빈도 표)와 질문, Wikipedia 규모의 df 예.
  - `bm25_scifact.py`: SciFact 색인, 질문마다 상위 100개, k1 x b 훑기. 뒤 lesson이 1단계 검색으로 쓴다.
  - `run.py`: 명령줄 실행. `../shared/`의 `scifact.py`(데이터), `eval_metrics.py`(지표)를 쓴다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/05-rag/01-bm25
uv run --group rag python run.py toy              # 단어별 점수, BM25와 TF-IDF 순위
uv run --group rag python run.py toy --b 0        # 길이 보정을 끄면 D2가 2위로
uv run --group rag python run.py scifact          # SciFact nDCG@10, recall@10, recall@100 -> results/bm25_scifact.csv
uv run --group rag python run.py scifact --grid   # k1 x b 25개 -> results/bm25_scifact_grid.csv
uv run --group rag pytest                         # 글의 숫자를 지키는 테스트
uv run --group rag python -m solutions.check      # 과제 답 확인
uv run --group rag jupyter lab walkthrough.ipynb  # 손으로 세기, k1 그림, SciFact에서 놓친 질문
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `bm25.py` `idf_lucene`, `idf_rsj` | 1을 더하는 것 하나로 음수 idf가 사라지는 곳 |
| 2 | `bm25.py` `length_norm`, `tf_part` | 괄호 1 - b + b x 길이/avgdl과 빈도 포화의 한 줄 식 |
| 3 | `bm25.py` `BM25Index.__post_init__` | 문서를 단어 -> (문서 번호, 빈도) 목록으로 뒤집는 곳 |
| 4 | `bm25.py` `BM25Index.term_scores` | 단어 하나의 목록만 열어 그 문서들의 점수만 채우는 곳 |
| 5 | `bm25.py` `BM25Index.scores` | 질문 단어의 중복을 빼고 단어별 점수를 더하는 곳 |
| 6 | `bm25.py` `tfidf_scores` | 같은 index로 포화·길이 보정 없이 세는 비교용 식 |
| 7 | `bm25_scifact.py` `bm25_run` | 점수 행렬에서 질문마다 상위 100개를 고르는 곳 |
| 8 | `../shared/eval_metrics.py` `ndcg_at_k`, `recall_at_k` | 순위 목록을 채점하는 식 |

## 바꿔 보기
1. `--k1`: 0.5와 2.0으로 바꾸면 D2(고양이 3번, 사료 3번)의 점수는 어느 쪽으로 움직일까? 빈도가 큰 문서일수록 k1에 민감하다.
2. `--b`: 0, 0.5, 1.0으로 바꾸며 D2와 D3의 순위가 뒤집히는 b를 찾는다.
3. `bm25.tokenize`에 끝의 s를 떼는 규칙을 넣고 SciFact를 다시 채점한다(`exercises.md` 과제 2).

## 예상 결과
`run.py toy`의 출력.

```
k1=1.2, b=0.75, avgdl=5.2
문서 길이   고양이    사료    추천  BM25 순위 TF-IDF 순위
D1     3  0.65  0.35  1.06  2.06   1   1.65   2
D2    12  0.66  0.35  0.00  1.01   3   2.20   1
D3     4  0.00  0.32  0.97  1.28   2   1.14   3
D4     4  0.60  0.00  0.00  0.60   4   0.51   4
D5     3  0.00  0.35  0.00  0.35   5   0.22   5
```

- idf는 고양이 0.539, 사료 0.288, 추천 0.875다. 원래 식(RSJ)은 고양이 -0.336, 사료 -1.099로 음수다.
- `--b 0`이면 D1 1.70, D2 1.30, D3 1.16으로 D2가 2위다. b = 1이면 D2는 0.95까지 내려간다.
- 평균 길이 문서에서 빈도 부분은 k1 = 1.2일 때 빈도 1, 3, 100에서 1.00, 1.57, 2.17이다.
- `run.py scifact`는 `{'ndcg@10': 0.6605, 'recall@10': 0.7876, 'recall@100': 0.8859}`를 찍는다. 색인 단어 35,734개, 평균 길이 225.2단어. BEIR 논문의 BM25(Elasticsearch, stemming 사용)는 nDCG@10 0.665다.
- `--grid`의 nDCG@10은 0.642(k1 2.0, b 0)에서 0.666(k1 1.2, b 1.0) 사이다. 모든 k1에서 b = 0이 가장 낮다.
- `pytest`는 이 폴더의 테스트 17개가 모두 통과한다.

## 더 읽기
- 블로그 글: 「BM25: 단어로 찾는 검색은 무엇을 셀까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Robertson & Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009: https://doi.org/10.1561/1500000019
- Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models", NeurIPS 2021 Datasets and Benchmarks: https://arxiv.org/abs/2104.08663
- Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020(SciFact): https://arxiv.org/abs/2004.14974
- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering", EMNLP 2020(Wikipedia passage 21,015,324개): https://arxiv.org/abs/2004.04906
- Lucene 코드(태그 releases/lucene/10.3.2)
  - k1 1.2, b 0.75 기본값: https://github.com/apache/lucene/blob/releases/lucene/10.3.2/lucene/core/src/java/org/apache/lucene/search/similarities/BM25Similarity.java#L75
  - idf 식: https://github.com/apache/lucene/blob/releases/lucene/10.3.2/lucene/core/src/java/org/apache/lucene/search/similarities/BM25Similarity.java#L85
  - 길이 보정: https://github.com/apache/lucene/blob/releases/lucene/10.3.2/lucene/core/src/java/org/apache/lucene/search/similarities/BM25Similarity.java#L103
- BEIR 채점 코드(commit ef83d29): https://github.com/beir-cellar/beir/blob/ef83d29307061c65d04b035b4f4e7c18bd8374af/beir/retrieval/evaluation.py
