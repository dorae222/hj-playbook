# 04. Reranker: 따로 읽어 고르고, 함께 읽어 다시 매기기

## 배우는 것
- embedding(bi-encoder)과 reranker(cross-encoder)가 질문과 문서의 가까움을 다르게 재는 방식. embedding은 따로 만든 두 벡터의 cosine이고, reranker는 둘을 한 입력으로 읽어 "yes"일 확률을 낸다. 글의 예제에서 답이 아닌 문서 B는 cosine 0.851이지만 reranker 점수는 0.076이다.
- reranker를 상위 후보에만 쓰는 이유. 문서 100만 개에서 질문 하나에 모델을 돌리는 횟수는 reranker만 쓰면 1,000,000번, embedding으로 100개를 고른 뒤 다시 매기면 101번이다.
- embedding을 만드는 contrastive 학습(InfoNCE)과 temperature. batch 안의 다른 짝을 오답으로 쓰다 보니, 같은 대상을 가리키는 후보(false negative)가 밀려난다. multi-positive loss로 묶으면 "짖는 강아지"와 강아지 클립이 0.32 대신 0.98로 남는다.
- reranker가 늘 순위를 올리지는 않는다는 것. SciFact에서 MS MARCO로 학습한 MiniLM cross-encoder는 BM25 순위를 0.6605에서 0.6782로 올리지만, bge-small(0.7127→0.6944)과 hybrid(0.7305→0.6896) 순위는 내린다. 과제 설명을 함께 읽는 Qwen3-Reranker-0.6B는 같은 hybrid 후보를 0.7830까지 올린다.
- 후보 수와 상한. 03에서 구한 oracle 상한(hybrid 후보 100개 0.9687)과 실제 reranker의 거리를 비교한다.

## 준비
- 앞 lesson: `01-bm25`(BM25), `02-dense-similarity`(bge-small 벡터 캐시), `03-hybrid-search`(min-max hybrid와 oracle 상한).
- 실행 환경: [CPU]. `run.py scifact`는 MiniLM으로 (질문, 문서) 짝 51,425개를 점수 내며, CPU로 처음 한 번 8분쯤 걸린다. 점수는 `.data/cache/`에 두고 다음부터 읽는다.
- [GPU 24GB] `gpu/qwen3_reranker.py`는 Qwen3-Reranker-0.6B로 같은 짝을 점수 낸다. GPU가 없으면 `results/qwen3_reranker_*.csv`와 `logs/`의 기록을 읽는다.
- 파일
  - `rerank.py`: yes 확률, 모델에 넣는 횟수, 상위 n개만 다시 놓기.
  - `rerank_toy.py`: Qwen3 글의 질문 하나·문서 넷 예제와 논문 표(MTEB-R, MMEB-v2).
  - `contrastive_toy.py`: 멀티모달 글의 짝 네 쌍 예제. cosine 표, temperature, InfoNCE·mask·multi-positive 학습.
  - `rerank_scifact.py`: SciFact dev에서 앞 단계 세 가지(BM25, bge-small, hybrid)의 상위 n개를 다시 매기고 상한과 비교.
  - `gpu/qwen3_reranker.py`: [GPU 24GB] Qwen3-Reranker-0.6B.
  - `run.py`: 명령줄 실행.

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/05-rag/04-reranker
uv run --group rag python run.py toy          # cosine과 reranker 점수, 모델에 넣는 횟수, 논문 표
uv run --group rag python run.py contrastive  # temperature, InfoNCE 학습, mask, multi-positive
uv run --group rag python run.py scifact      # MiniLM으로 다시 매김 -> results/rerank_*.csv
uv run --group rag pytest                     # 글의 숫자를 지키는 테스트
uv run --group rag python -m solutions.check  # 과제 답 확인
uv run --group rag jupyter lab walkthrough.ipynb
# [GPU 24GB] 트랙 폴더에서, run.py scifact를 먼저 돌린 뒤
cd .. && uv run --group rag python 04-reranker/gpu/qwen3_reranker.py
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `rerank.py` `yes_probability` | log_softmax 식과 sigmoid(yes - no)가 같은 값이라는 한 줄 |
| 2 | `rerank.py` `model_calls`, `rerank_top` | 두 단계 검색의 횟수와, 앞 n개만 다시 놓고 뒤는 그대로 두는 곳 |
| 3 | `contrastive_toy.py` `row_losses` | InfoNCE, mask, multi-positive가 분자와 분모의 어느 열만 바꾸는지 |
| 4 | `contrastive_toy.py` `train` | 모델 대신 벡터 여덟 개를 SGD로 움직이는 학습 |
| 5 | `rerank_scifact.py` `pairs_to_score`, `cached_scores` | 질문마다 다시 매길 문서만 모아 한 번씩 점수 내는 곳 |
| 6 | `rerank_scifact.py` `depth_rows` | 후보 수별 nDCG@10과 같은 후보의 oracle 상한을 한 행에 놓는 곳 |
| 7 | `gpu/qwen3_reranker.py` `Scorer` | prompt 꼴, "yes"/"no" token id, 마지막 위치 logit만 만드는 `logits_to_keep=1` |

## 바꿔 보기
1. `rerank_toy.LOGITS`에서 B의 yes logit을 몇보다 크게 하면 C를 넘을까(`exercises.md` 과제 1)?
2. `contrastive_toy.TAU`를 1.0과 0.02로 바꿔 200 step 학습하면 false negative(강아지 클립)는 얼마나 밀려날까(과제 2)?
3. 앞 단계 순위와 MiniLM 순위를 RRF로 섞으면 MiniLM이 잃은 점수를 되찾을까(과제 3)?
4. `rerank_scifact.CROSS_ENCODER`를 `cross-encoder/ms-marco-MiniLM-L12-v2`로 바꾸면 SciFact에서 순위를 내리는 일이 줄어들까? 같은 MS MARCO로 학습한 모델이다.

## 예상 결과
- `run.py toy`: cosine A 0.987, C 0.933, B 0.851, D 0.373. reranker A 0.982, C 0.731, B 0.076, D 0.002. 순위는 둘 다 A > C > B > D다. 문서 100만 개면 reranker만 1,000,000번, 두 단계 101번. MTEB-R 61.82에 reranker 0.6B, 4B, 8B를 붙이면 +3.98, +7.94, +7.20.
- `run.py contrastive`: 학습 전 짝이 1위인 행 1/4, "짖는 강아지" 행의 정답 확률 0.068(loss 2.685), 평균 loss 1.304. InfoNCE 10 step 뒤 평균 loss 0.064, 4/4. 200 step 뒤 "짖는 강아지"-강아지 클립 cosine은 InfoNCE 0.32, mask 0.32, multi-positive 0.98.
- `run.py scifact`(SciFact dev nDCG@10, 상위 n개를 다시 매김, `results/rerank_depth.csv`와 `results/qwen3_reranker_depth.csv`)

| 앞 단계 | 그대로 | MiniLM n=10 | MiniLM n=100 | Qwen3 n=10 | Qwen3 n=100 | 상한 n=100 |
|---|---|---|---|---|---|---|
| BM25 | 0.6605 | 0.6740 | 0.6782 | 0.7190 | 0.7551 | 0.8878 |
| bge-small cosine | 0.7127 | 0.7086 | 0.6944 | 0.7502 | 0.7704 | 0.9420 |
| min-max top alpha=0.7 | 0.7305 | 0.7106 | 0.6896 | 0.7565 | 0.7830 | 0.9687 |

- MiniLM은 후보를 늘릴수록 bge-small과 hybrid 순위를 더 내린다. Qwen3-Reranker는 세 앞 단계 모두 후보를 늘릴수록 오른다. 그래도 상한(0.9687)까지는 0.19가 남는다.
- MiniLM은 CPU로 짝 약 100개/초, Qwen3-Reranker-0.6B는 24GB GPU 한 장에서 짝 51,425개에 554초(bf16, batch 32)였다.
- `pytest`는 이 폴더의 테스트 28개가 모두 통과한다.

## 더 읽기
- 블로그 글: 「Qwen3 Embedding과 Reranker: 같은 LLM으로 가까움을 어떻게 다르게 측정할까?」, 「글, 이미지, 영상을 한 벡터 공간에서 찾으려면 무엇을 학습할까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- 같이 읽을 글: 「Hybrid Search를 문서 5개로 계산해 보기: BM25, Dense, RRF, Reranking」, 「DPR의 BERT dual encoder와 in-batch negative 학습」 ([blog.dorae222.com](https://blog.dorae222.com))
- Zhang et al., "Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models", 2025: https://arxiv.org/abs/2506.05176
- Li et al., "Qwen3-VL-Embedding and Qwen3-VL-Reranker", 2026: https://arxiv.org/abs/2601.04720
- Lu et al., "Omni2Vec: From Omni-Modal Language Models to Unified Embeddings", 2026: https://arxiv.org/abs/2612.09747
- van den Oord et al., "Representation Learning with Contrastive Predictive Coding"(InfoNCE), 2018: https://arxiv.org/abs/1807.03748
- Nogueira, Cho, "Passage Re-ranking with BERT", 2019: https://arxiv.org/abs/1901.04085
- Thakur et al., "BEIR"(BM25 + CE, SciFact 0.688), NeurIPS 2021 Datasets and Benchmarks: https://arxiv.org/abs/2104.08663
- 모델 카드: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 , https://huggingface.co/Qwen/Qwen3-Reranker-0.6B
