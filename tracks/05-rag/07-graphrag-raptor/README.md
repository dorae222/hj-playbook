# 07. GraphRAG와 RAPTOR: 답이 여러 chunk에 흩어진 질문에는 무엇을 검색해 넣을까

## 배우는 것
- RAPTOR tree. chunk를 Gaussian Mixture로 묶고, 묶음마다 요약 노드를 만들고, 요약을 다시 묶어 층을 쌓는다. 신데렐라 이야기를 chunk 6개로 자른 예제에서 줄거리 질문에 300 token을 주면 chunk만 검색은 사건 6개 중 3개를 담고, 모든 노드를 한 줄에 놓고 검색하는 collapsed tree는 230 token으로 6개를 모두 담는다.
- collapsed tree와 tree traversal. 세부 질문(마법은 몇 시에 풀릴까)에서 collapsed tree는 chunk c3(cosine 0.949)을 먼저 고른다. 위에서부터 층마다 하나씩 내려가는 tree traversal은 두 질문 모두 r, s2, chunk 하나를 가져와 360 token을 쓴다.
- GraphRAG의 index. chunk에서 entity와 relationship을 뽑아 knowledge graph를 만들고(예제는 entity 13개, edge 14개), microsoft/graphrag와 같은 Leiden 함수와 기본 설정으로 community 3개로 나눈다(modularity 0.494). community 요약 3개는 81 token이다.
- 문서 전체를 묻는 질문에서 vector RAG가 놓치는 것. all-mpnet-base-v2 cosine으로 40 token을 채우면 c2, c3 두 chunk가 들어가고 둘 다 설계 이야기다. window를 100 token으로 늘려도 주제는 셋 중 둘이다. GraphRAG는 요약 셋을 map-reduce로 읽어 세 주제를 모두 담는다.
- 논문 표 읽기. RAPTOR Table 1·2에서 tree를 더하면 SBERT 기준 0.47~1.7 point 오르고, Table 18에서 가져온 노드 가운데 요약 노드는 18.5~57.4%다. GraphRAG Table 2에서 맨 위 level 요약(C0)은 원문 전체(TS)의 2.6%(Podcast)만 읽고, Table 6에서 comprehensiveness win rate는 vector RAG에 71.92, TS에 50.24다.
- 실제 데이터에서 층 더하기. SciFact 초록마다 문장을 묶어 묶음 노드와 문서 노드를 더하고 collapsed tree로 검색한다. 1,500자 예산에서 근거가 다 들어간 비율은 문장만 0.7713, 문장+묶음 0.7394다. 요약 없이 문장을 이은 묶음 노드는 세부 질문에서 예산만 나눠 가진다.

## 준비
- 앞 lesson: `05-chunking`(Chunk, paste_budget, evidence_hit, stable_order), `06-rag-evaluation`(문장 목록 Sentences와 질문 벡터).
- 실행 환경: [CPU]. 장난감 예제는 바로 끝난다. `run.py graphrag`는 처음 한 번 all-mpnet-base-v2(약 420MB, Apache 2.0)를 받는다. `run.py scifact`는 05가 만든 bge-small 문장 벡터 캐시를 읽으면 GMM 묶기를 포함해 10초 안쪽이다.
- 데이터
  - SciFact(claim CC BY 4.0, 초록 ODC-By 1.0). 처음 실행할 때 `shared/scifact.py`가 원본 묶음을 `.data/`에 받는다. 저장소에는 넣지 않는다.
  - `data/raptor_tables.json`: RAPTOR 논문 Table 1(NarrativeQA METEOR), Table 2(QuALITY Accuracy, QASPER Answer F1), Table 18(요약 노드 비율)을 옮겨 적은 것.
  - `data/graphrag_tables.json`: GraphRAG 논문 Table 2(질문 하나에 읽는 단위와 token), Table 6(win rate), Table 3(답의 사실 문장 수).
- 파일
  - `raptor_toy.py`: RAPTOR 글의 예제. chunk 6개로 tree를 쌓고 세 검색 방법을 같은 예산에서 비교한다.
  - `graph_toy.py`: GraphRAG 글의 예제. chunk 8개의 graph, Leiden community, token 수, map-reduce, win rate, vector RAG의 context window.
  - `raptor_graphrag_tables.py`: 두 논문의 표를 읽어 차이와 비율을 계산한다.
  - `raptor_scifact.py`: SciFact에 묶음 층과 문서 층을 더한 index 넷을 만들고, 글자 예산마다 근거가 들어갔는지 센다.
  - `run.py`: 명령줄 실행.

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/05-rag/07-graphrag-raptor
uv run --group rag python run.py raptor       # tree와 세 검색 방법 -> results/raptor_toy.csv
uv run --group rag python run.py graphrag     # graph, community, vector RAG -> results/graphrag_*.csv
uv run --group rag python run.py papers       # RAPTOR Table 1·2·18, GraphRAG Table 2·3·6
uv run --group rag python run.py scifact      # 층을 더한 index 넷 -> results/raptor_scifact*.csv
uv run --group rag pytest                     # 글의 숫자를 지키는 테스트
uv run --group rag python -m solutions.check  # 과제 답 확인
uv run --group rag jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `raptor_toy.py` `cluster`, `parent`, `build_tree` | GMM으로 묶고, 요약 노드의 벡터를 자식 평균의 방향으로 두고, 사건을 합집합으로 올리는 곳 |
| 2 | `raptor_toy.py` `fill`, `flat`, `collapsed`, `traversal` | 같은 `fill`에 후보만 바꿔 넣는 두 방법과, 층마다 하나씩 내려가는 traversal |
| 3 | `graph_toy.py` `edge_weights`, `community_groups`, `leiden` | relationship이 나온 chunk 수가 edge weight가 되고, graphrag 기본 인자로 Leiden을 부르는 곳 |
| 4 | `graph_toy.py` `map_reduce_order`, `win_rate`, `fill_window` | 0점을 버리고 점수순으로 reduce에 넣기, 100/50/0 평균, 넘치면 멈추는 vector RAG |
| 5 | `raptor_scifact.py` `n_clusters`, `doc_nodes`, `build_tree` | 초록마다 묶음 수를 정하고(같은 문장이 반복되면 줄인다), 묶음 노드와 문서 노드를 만드는 곳 |
| 6 | `raptor_scifact.py` `indexes`, `score_index` | 층을 합쳐 한 번에 순위를 매기는 collapsed tree와, 붙은 노드 가운데 위층 비율을 세는 곳 |

## 바꿔 보기
1. 예산을 100, 200, 400으로 바꾸면 두 방법이 담는 사건 수는 어떻게 될까? 세부 질문에 400을 주면 왜 노드 셋에 사건이 둘뿐일까(`exercises.md` 과제 1)?
2. Leiden의 resolution을 0.25와 2.0으로 바꾸면 community는 몇 개가 되고 modularity는 어떻게 될까(과제 2)?
3. SciFact의 묶음 크기를 문장 2개, 5개로 바꾸면 evidence_hit는 어떻게 변할까(과제 3)?
4. `graph_toy.HELPFULNESS`에서 전체 질문의 C 점수를 0으로 두면 reduce에 들어가는 요약과 담기는 주제는 어떻게 될까?

## 예상 결과
- `run.py raptor`(`results/raptor_toy.csv`). 요약 노드 벡터는 s1 (0.973, 0, 0.23), r (0.523, 0.426, 0.738)이다.

| 질문 | 방법 | 고른 노드 | token | 사건(6개 중) |
|---|---|---|---|---|
| detail | chunks only | c3 c4 c1 | 300 | 3 |
| detail | collapsed tree | c3 s2 | 230 | 2 |
| detail | tree traversal | r s2 c3 | 360 | 6 |
| theme | chunks only | c4 c2 c5 | 300 | 3 |
| theme | collapsed tree | r c4 | 230 | 6 |
| theme | tree traversal | r s2 c4 | 360 | 6 |

  - 줄거리 질문의 cosine은 r 0.974, c4 0.816, c2 0.775, s2 0.754, c5 0.730, s1 0.695 순서다. 세부 질문에서는 c3 0.949, r 0.570이다.
- `run.py graphrag`: entity 13, edge 14, modularity 0.494. c3은 community A와 B 양쪽에, c7·c8은 A와 C 양쪽에 정보를 준다. reduce 순서는 전체 질문 B > A > C, 설계자 질문 B > A(C는 0점이라 버림). win rate(6승 2무 2패)는 70이다.

| community | entity | 요약 token |
|---|---|---|
| A | City Council, Halden Bridge, Lumen River, Mira Ost, Repair Budget | 30 |
| B | Arno Vell, City Guide, Lantern Festival, Lumen Bridge, Night Lamps, Tourism Office | 31 |
| C | Inspectors, Steel Cables | 20 |

  - vector RAG(`results/graphrag_vector.csv`, `results/graphrag_window.csv`). 전체 질문의 cosine은 c2 0.296, c3 0.261, c8 0.261, c1 0.256, c7 0.238, c5 0.203, c4 0.197, c6 0.152로 좁은 범위에 몰린다. 설계자 질문은 c1이 0.687로 앞선다.

| context window(token) | 넣은 chunk | token | 주제 수(3개 중) |
|---|---|---|---|
| 20 | c2 | 19 | 1 |
| 40 | c2 c3 | 40 | 1 |
| 80 | c2 c3 c8 | 63 | 2 |
| 100 | c2 c3 c8 c1 | 81 | 2 |
| 120 | c2 c3 c8 c1 c7 | 104 | 2 |
| 152 | 8개 모두 | 152 | 3 |

  - 요약 81 token과 같은 양(100 token window에 81 token)을 넣어도 vector RAG는 주제 둘에 그친다. 세 주제를 다 담으려면 원문 전체 152 token이 든다.
- `run.py papers`: RAPTOR에서 SBERT 기준 tree를 더한 차이는 NarrativeQA +1.05, QuALITY +1.7, QASPER +0.47이고, BM25의 NarrativeQA가 +3.05로 가장 크다. GraphRAG Table 2에서 C0은 TS의 2.6%(Podcast, TS가 38.1배)와 2.3%(News, 42.9배)를 읽는다. Table 3에서 답 하나의 사실 문장 수는 C0 32.21, SS 26.50(Podcast)이다.
- `run.py scifact`(dev 근거 있는 claim 188개, 묶음 노드 16,807개, 평균 2.73문장, `results/raptor_scifact.csv`). 값은 근거 묶음 하나가 다 들어간 비율이다.

| index | 750자 | 1,500자 | 3,000자 | 1,500자의 위층 노드 비율 |
|---|---|---|---|---|
| sentences only | 0.6755 | 0.7713 | 0.8032 | 0 |
| clusters only | 0.4415 | 0.6543 | 0.7394 | 0.977 |
| sentences+clusters | 0.5479 | 0.7394 | 0.7926 | 0.564 |
| sentences+clusters+docs | 0.5532 | 0.7234 | 0.8085 | 0.679 |

  - 문장만 쓴 index는 05-chunking의 sent1과 같은 값이다. 위층을 더하면 1,500자 이하에서는 오히려 낮아지고, 3,000자에서만 문서 층을 더한 쪽이 0.8085로 조금 높다. 묶음만 쓴 index의 위층 비율이 1이 아닌 것은 문장이 하나뿐인 묶음이 있기 때문이다.
  - 근거 묶음에 문장이 둘 이상인 claim 24개만 보아도(`results/raptor_scifact_subset.csv`) 1,500자에서 문장만 0.5833, 묶음만 0.4583, 문장+묶음 0.5417, 문장+묶음+문서 0.5417이다. 흩어진 근거를 모으는 데에도 요약 없는 묶음은 도움이 되지 않는다.
  - RAPTOR Table 18에서 요약 노드 비율이 가장 낮은 데이터셋이 QASPER(논문 속 세부 질문)인 것과 같은 방향이다. RAPTOR의 이득은 LLM 요약이 여러 chunk의 내용을 짧게 간추린다는 데서 온다. 이 실험은 그 요약을 빼면 무엇이 남는지 보인다.
- `pytest`는 이 폴더의 테스트 34개가 모두 통과한다. `results/graphrag_*.csv`나 `results/raptor_scifact*.csv`가 없으면 그 테스트는 건너뛴다.

## 더 읽기
- 블로그 글: 「RAPTOR: 답이 여러 chunk에 흩어진 질문은 무엇을 검색해야 할까?」, 「GraphRAG: 문서 전체를 묻는 질문에 답하려면 매번 원문을 전부 읽어야 할까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- 다음에 읽을 글: 「문서를 다시 잘라 넣는 동안 검색은 무엇을 볼까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Sarthi et al., "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval", ICLR 2024: https://arxiv.org/abs/2401.18059, 코드 https://github.com/parthsarthi03/raptor
- Edge et al., "From Local to Global: A GraphRAG Approach to Query-Focused Summarization": https://arxiv.org/abs/2404.16130, 코드 https://github.com/microsoft/graphrag
- Traag et al., "From Louvain to Leiden: guaranteeing well-connected communities", Scientific Reports 2019: https://arxiv.org/abs/1810.08473
- embedding 모델: https://huggingface.co/sentence-transformers/all-mpnet-base-v2
- Wadden et al., "Fact or Fiction: Verifying Scientific Claims"(SciFact), EMNLP 2020: https://arxiv.org/abs/2004.14974
