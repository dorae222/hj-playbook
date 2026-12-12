# 06. RAG 평가: 틀린 답이 검색 탓인지 생성 탓인지 어떻게 가를까

## 배우는 것
- ARES의 세 축. Context Relevance(가져온 chunk가 질문과 관련 있나), Answer Faithfulness(답이 chunk에 적힌 말인가), Answer Relevance(답이 질문에 답하나). 뉴스 chunk 6개 예제에서 두 시스템의 점수는 정답 수 하나로 보면 4/6로 같다. 축을 나눠 보면 한쪽은 검색이(CR 4, AF 6), 다른 쪽은 생성이(CR 6, AF 4) 틀렸다.
- judge를 학습시킬 negative. 다른 주제의 chunk(weak negative)는 단어 겹침만으로도 21개 중 20개를 가른다. 같은 주제의 다른 chunk(strong negative)는 9개 중 2개만 가른다. t3 질문의 정답 chunk(0.396)보다 같은 주제의 t2(0.408)가 단어를 더 많이 나눠 갖기 때문이다.
- 논문 표 읽기. ARES Table 1은 성적을 미리 아는 가짜 RAG 시스템의 출력을 judge가 맞게 채점한 비율(%)이다. 여섯 데이터셋 평균에서 Context Relevance는 ARES가 RAGAS보다 59.9%p 높고, Answer Relevance에서는 차이가 14.4%p로 줄어든다.
- Self-RAG가 검색할지와 어느 답을 고를지 정하는 식. Retrieve token 비율 $p(\text{Yes})/(p(\text{Yes})+p(\text{No}))$가 $\delta = 0.2$보다 크면 검색한다. 후보 segment는 $f = p(y) + 1.0\,s_\text{IsRel} + 1.0\,s_\text{IsSup} + 0.5\,s_\text{IsUse}$로 고른다. 생성 확률이 가장 높은 y1(0.62, 근거 없음, f 1.295)을 두고 근거가 맞는 y2(f 2.812)를 고른다.
- 실제 데이터에서 judge를 학습하고 PPI로 보정하기. SciFact dev claim 188개에서 BM25와 bge-small이 1위로 가져온 문장이 근거 문장인 비율(실제 CR)은 0.378, 0.410이다. judge 점수만 보면 0.63~1.0으로 부푼다. 사람 라벨 50개로 PPI(prediction-powered inference) 보정을 하면 0.31~0.48로 내려오고, 95% 구간은 모두 실제 값을 품는다.

## 준비
- 앞 lesson: `01-bm25`(BM25Index), `02-dense-similarity`(bge-small 벡터 캐시), `05-chunking`(문장 chunk와 stable_order).
- 실행 환경: [CPU]. 장난감 예제는 바로 끝난다. `run.py scifact`는 05가 만든 문장 벡터 캐시와 02·03의 질문 벡터 캐시를 읽으면 몇 초다. 캐시가 없으면 bge-small로 문장 45,952개와 train claim을 처음 한 번 인코딩한다(CPU로 몇 분).
- 데이터
  - SciFact(claim CC BY 4.0, 초록 ODC-By 1.0). 처음 실행할 때 `shared/scifact.py`가 원본 묶음을 `.data/`에 받는다. 저장소에는 넣지 않는다.
  - `data/ares_table1.json`: ARES 논문 Table 1의 정확도 행(Context Relevance, Answer Relevance)을 옮겨 적은 것.
  - `data/selfrag_ablation.json`: Self-RAG 논문 Figure 3(a)의 추론 방법별 PopQA·PubHealth 정확도.
- 파일
  - `ares_toy.py`: ARES 글의 뉴스 chunk 6개 예제. 두 시스템을 세 축으로 채점하고, 단어 겹침 judge로 weak·strong negative를 가른다.
  - `selfrag_toy.py`: Self-RAG 글의 예제. Retrieve threshold와 critique 점수로 후보를 고른다.
  - `paper_tables.py`: 두 논문의 표를 읽어 평균과 행을 만든다.
  - `judge_scifact.py`: SciFact에서 judge 셋(단어 겹침, weak로 학습, weak+strong으로 학습)을 만들고, 두 검색기의 CR을 judge와 PPI로 잰다.
  - `run.py`: 명령줄 실행.

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/05-rag/06-rag-evaluation
uv run --group rag python run.py ares         # 세 축 채점과 단어 겹침 judge -> results/ares_toy.csv
uv run --group rag python run.py selfrag      # Retrieve 판단과 후보 점수 -> results/selfrag_toy.csv
uv run --group rag python run.py papers       # ARES Table 1 평균, Self-RAG Figure 3(a)
uv run --group rag python run.py scifact      # judge 정확도, 시스템 CR과 PPI -> results/judge_accuracy.csv, results/system_cr.csv
uv run --group rag pytest                     # 글의 숫자를 지키는 테스트
uv run --group rag python -m solutions.check  # 과제 답 확인
uv run --group rag jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `ares_toy.py` `label`, `system_scores` | 세 축의 라벨을 (질문, chunk, 답)에서 따로 매기는 곳. CR은 chunk만, AF는 chunk와 답, AR은 질문과 답을 본다 |
| 2 | `ares_toy.py` `judge_pairs`, `strong_fallback` | weak negative는 다른 주제, strong negative는 같은 주제의 다른 chunk. 같은 주제가 없으면 단어가 가장 많이 겹치는 chunk |
| 3 | `ares_toy.py` `unseparable` | 정답 짝보다 점수가 높은 strong negative를 찾는 곳. 문턱 하나로는 가를 수 없는 짝이다 |
| 4 | `selfrag_toy.py` `should_retrieve`, `s_sup`, `s_use`, `segment_score` | Retrieve 비율, Partially supported에 0.5를 주는 곳, IsUse 1~5점의 가중 평균 |
| 5 | `judge_scifact.py` `make_pairs` | 근거 문장 하나마다 positive 1, strong 1, weak 2를 만드는 곳 |
| 6 | `judge_scifact.py` `features`, `train_judge`, `TRAIN_KINDS` | [q·s, \|q−s\|] 위의 logistic regression. 두 judge의 negative 수를 같게 맞춘 곳 |
| 7 | `judge_scifact.py` `ppi`, `system_rows` | 라벨 없는 곳의 judge 평균에서 라벨 단 곳의 (judge − 사람) 평균을 빼는 한 줄과 분산 두 항 |

## 바꿔 보기
1. 단어 겹침 judge의 문턱을 0에서 올리면 정답 짝을 놓치지 않고 strong negative를 몇 개까지 가를까(`exercises.md` 과제 1)?
2. Self-RAG의 critique weight를 모두 줄이면 어디서 y1을 고르게 될까(과제 2)?
3. PPI의 사람 라벨 수를 20, 50, 100, 150으로 바꾸면 구간 폭은 어떻게 될까? 사람 라벨만 쓴 구간보다 좁을까(과제 3)?
4. `judge_scifact.TRAIN_KINDS`에서 weak+strong judge를 strong 2개로만 학습시키면 positive 정확도는 더 떨어질까?

## 예상 결과
- `run.py ares`(`results/ares_toy.csv`)

| 시스템 | Context Relevance | Answer Faithfulness | Answer Relevance |
|---|---|---|---|
| weak retrieval | 4 | 6 | 4 |
| weak generation | 6 | 4 | 4 |

  - 단어 겹침 judge: positive 6/6, weak 20/21, strong 2/9. 가를 수 없는 짝은 t3 질문의 정답 chunk 0.396과 strong negative t2 0.408이다.
- `run.py selfrag`: q1 비율 0.70이라 검색, q0 비율 0.10이라 검색하지 않음. 후보 점수(`results/selfrag_toy.csv`)

| 후보 | p(y) | IsRel | IsSup | IsUse | f |
|---|---|---|---|---|---|
| y1 | 0.62 | 0.30 | 0.20 | 0.35 | 1.295 |
| y2 | 0.55 | 0.95 | 0.90 | 0.825 | 2.8125 |
| y3 | 0.40 | 0.80 | 0.70 | -0.45 | 1.675 |

- `run.py papers`: Context Relevance 평균 RAGAS 23.3, GPT-3.5 judge 74.53, ARES 83.22. Answer Relevance 평균 RAGAS 73.67, GPT-3.5 judge 73.0, ARES 88.02(차이 14.35, 글에서는 14.4). Self-RAG Figure 3(a)에서 PopQA는 45.5, 41.8, 28.3, 24.7로 갈리고 PubHealth는 72.6~73.5로 거의 같다.
- `run.py scifact`(dev 근거 있는 claim 188개, 짝 positive 366, weak 732, strong 366)

| judge | positive | weak | strong |
|---|---|---|---|
| word overlap | 0.8497 | 0.9167 | 0.3716 |
| trained on weak | 0.8361 | 0.9959 | 0.4836 |
| trained on weak+strong | 0.5519 | 1.0 | 0.7787 |

  - strong negative로 학습하면 strong 정확도가 0.48에서 0.78로 오르지만 positive 정확도가 0.84에서 0.55로 떨어진다. bge-small cosine 평균이 positive 0.750, strong 0.663, weak 0.509로, strong negative는 weak보다 근거 문장 쪽에 훨씬 가깝다. 이것을 밀어내도록 학습하면 경계가 positive 쪽으로 옮겨 간다.
  - 시스템 CR(`results/system_cr.csv`, 사람 라벨 50개, seed 0)

| 시스템 | 실제 CR | judge | judge 평균 | PPI | 95% 구간 |
|---|---|---|---|---|---|
| BM25 | 0.3777 | word overlap | 1.0 | 0.4000 | 0.263~0.537 |
| BM25 | 0.3777 | trained on weak | 0.8723 | 0.3896 | 0.239~0.540 |
| BM25 | 0.3777 | trained on weak+strong | 0.6330 | 0.3087 | 0.147~0.471 |
| bge-small | 0.4096 | word overlap | 0.9681 | 0.4638 | 0.320~0.607 |
| bge-small | 0.4096 | trained on weak | 1.0 | 0.4800 | 0.340~0.620 |
| bge-small | 0.4096 | trained on weak+strong | 0.9362 | 0.4203 | 0.273~0.568 |

  - 학습한 judge는 bge-small이 가져온 문장에 더 후하다(1.0, 0.94). judge의 입력이 같은 bge-small 벡터라서, 그 벡터 공간에서 가까운 문장을 고르는 검색기의 1위를 관련 있다고 보기 쉽다. 평가에 쓰는 모델과 평가받는 검색기가 같은 표현을 쓰면 이런 편향이 생긴다.
- `pytest`는 이 폴더의 테스트 30개가 모두 통과한다. `results/judge_accuracy.csv`와 `results/system_cr.csv`가 없으면 SciFact 테스트는 건너뛴다.

## 더 읽기
- 블로그 글: 「ARES: RAG 답이 틀렸을 때 검색 탓인지 생성 탓인지 어떻게 가를까?」, 「Self-RAG: 검색한 문서가 답을 흐리지 않게 하려면 모델은 무엇을 판단해야 할까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- 다음에 읽을 글: 「Agentic RAG: 검색을 몇 번 할지 모델이 정하면 무엇이 달라질까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Saad-Falcon et al., "ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems", NAACL 2024: https://arxiv.org/abs/2311.09476
- Es et al., "RAGAS: Automated Evaluation of Retrieval Augmented Generation", EACL 2024 demo: https://arxiv.org/abs/2309.15217
- Asai et al., "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection", ICLR 2024: https://arxiv.org/abs/2310.11511, 코드 https://github.com/AkariAsai/self-rag
- Angelopoulos et al., "Prediction-Powered Inference", Science 2023: https://arxiv.org/abs/2301.09633
- Wadden et al., "Fact or Fiction: Verifying Scientific Claims"(SciFact), EMNLP 2020: https://arxiv.org/abs/2004.14974
