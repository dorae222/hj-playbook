# 05. Chunking: 문서를 얼마나 잘라 넣어야 답이 적힌 문장이 남을까

## 배우는 것
- RAG가 모델을 다시 학습하지 않고 새 문서로 답하는 방식. RAG-Sequence는 고른 문서마다 답의 확률을 내고 문서 확률로 가중 합한다: $p(y \mid x) = \sum_z p(z \mid x)\, p(y \mid x, z)$. 문서 세 개 예제에서 index의 규정 하나만 바꿔 끼우면 답이 "주 2일"에서 "주 3일"로 바뀐다(둘 다 확률 0.7386).
- index의 크기. 논문의 Wikipedia index는 문서 21,015,300개 × 768차원, 값 16,139,750,400개로 BART-large parameter(406M)의 39.8배다.
- chunk 크기와 겹침이 prompt에 붙는 문장을 정한다는 것. 여섯 문장 규정을 한 문장씩 자르면 답이 적힌 "단, 2025년부터 이 한도는 주 3일이다."가 빠지고(41자), 두 문장씩 자르거나(83자) 한 문장씩 겹치게 자르면(86자) 들어간다.
- 실제 데이터에서 재는 법. SciFact dev claim 188개에서 근거 문장 묶음이 prompt에 통째로 들어간 비율(evidence hit)을 chunk 크기, 겹침, 제목 붙이기, 검색기(BM25, bge-small)마다 센다.
- 고르는 수(top-5)를 같게 두면 큰 chunk가 이기지만, 붙이는 글자 수(예산)를 같게 두면 작은 chunk가 이긴다는 것. 비교할 때는 prompt에 들어간 글자를 맞춰야 한다.

## 준비
- 앞 lesson: `01-bm25`(BM25Index), `02-dense-similarity`(bge-small과 질문 벡터 캐시).
- 실행 환경: [CPU]. `run.py rag`와 `run.py toy`는 바로 끝난다. `run.py scifact`는 chunk 벡터 여덟 벌(문장 약 18만 개 분량)을 bge-small로 만드느라 CPU로 처음 한 번 20분쯤 걸린다. 벡터는 `.data/cache/`에 두고 다음부터 읽는다.
- 데이터: SciFact(claim CC BY 4.0, 초록 ODC-By 1.0). 처음 실행할 때 `shared/scifact.py`가 원본 묶음을 `.data/`에 받는다. 저장소에는 넣지 않는다.
- 파일
  - `chunking.py`: 문장 단위로 자르기(size, overlap, 제목), top-k와 글자 예산으로 붙이기, 근거 문장이 들어갔는지 세기.
  - `chunk_toy.py`: RAG 글의 문서 세 개 예제(RAG-Sequence, index 바꿔 끼우기, index 크기)와 chunking 글의 여섯 문장 규정 예제.
  - `chunk_scifact.py`: SciFact 초록을 여러 방법으로 자르고, 두 검색기로 고르고, 붙인 글에 근거가 들어갔는지 센다.
  - `run.py`: 명령줄 실행.

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/05-rag/05-chunking
uv run --group rag python run.py rag          # 문서 세 개: p(y|x)와 index 바꿔 끼우기, index 크기
uv run --group rag python run.py toy          # 여섯 문장 규정 -> results/chunk_toy.csv
uv run --group rag python run.py scifact      # SciFact 72가지 조합 -> results/chunk_scifact.csv
uv run --group rag pytest                     # 글의 숫자를 지키는 테스트
uv run --group rag python -m solutions.check  # 과제 답 확인
uv run --group rag jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `chunk_toy.py` `rag_sequence` | 상위 k개 점수의 softmax가 p(z\|x), generator 표와의 곱이 p(y\|x)가 되는 세 줄 |
| 2 | `chunking.py` `windows` | stride = size - overlap으로 창을 놓고, 마지막 창이 앞 창에 다 포함되면 멈추는 곳 |
| 3 | `chunking.py` `chunk_doc`, `Chunk.text` | 제목을 chunk 글 앞에 붙이는 곳. 붙인 제목도 검색 점수와 글자 수에 들어간다 |
| 4 | `chunk_toy.py` `toy_round`, `count` | 질문 단어 횟수의 합으로 점수를 내고, 동점이면 앞 chunk를 먼저 고르는 순서 |
| 5 | `chunking.py` `paste_top_k`, `paste_budget` | 겹친 문장은 한 번만 세고, 예산을 넘는 chunk는 문장 단위로 잘라 멈추는 곳 |
| 6 | `chunking.py` `evidence_hit`, `evidence_recall` | 근거 묶음 하나라도 통째로 들어갔나, 근거 문장 몇 개가 들어갔나 |
| 7 | `chunk_scifact.py` `spec_rows` | 자르는 방법 하나로 검색기 둘 × 고르는 방법 넷의 행을 만드는 곳 |

## 바꿔 보기
1. 한 문장 chunk 그대로 고르는 수 k만 3, 4로 늘리면 답 문장이 들어갈까? 붙는 글자는 몇 자일까(`exercises.md` 과제 1)?
2. 옛 규정을 지우지 않고 $z_4$로 더하면 RAG의 답은 어떻게 될까(과제 2)?
3. SciFact에서 세 문장 chunk의 겹침을 0, 1, 2로 바꾸면 같은 예산의 evidence hit은 어떻게 될까(과제 3)?
4. `chunk_scifact.BUDGETS`에 6,000을 더하면 초록 통째(doc)가 문장 chunk를 따라잡을까?

## 예상 결과
- `run.py rag`: 2024년 index는 top [z1, z3], p(z\|x) [0.7311, 0.2689], p(y\|x) "주 2일" 0.7386, "주 3일" 0.1172. 2025년 index는 같은 문서 확률에 "주 2일" 0.1172, "주 3일" 0.7386. index 값 16,139,750,400개, BART-large의 39.8배.
- `run.py toy`(질문 "재택근무는 주 며칠까지 되나요?", 상위 2개, `results/chunk_toy.csv`)

| 자르기 | chunk 수 | 점수 | 붙은 문장 | 답 문장 | 붙은 글자 |
|---|---|---|---|---|---|
| 한 문장 | 6 | 1 2 1 2 0 0 | 2, 4 | 빠짐 | 41 |
| 두 문장 | 3 | 3 3 0 | 1~4 | 들어감 | 83 |
| 세 문장 | 2 | 4 2 | 1~6 | 들어감 | 117 |
| 두 문장, 한 문장 겹침 | 5 | 3 3 3 2 0 | 1~3 | 들어감 | 86 |

- `run.py scifact`(SciFact dev 근거 있는 claim 188개, evidence hit, `results/chunk_scifact.csv`). top-5는 chunk 5개를 붙이고, 1,500자는 상위부터 1,500자까지 붙인다.

| 자르기 | index chunk 수 | BM25 top-5 | bge-small top-5 | BM25 1,500자 | bge-small 1,500자 |
|---|---|---|---|---|---|
| 한 문장 | 45,952 | 0.5532 (814자) | 0.7500 (935자) | 0.6064 | 0.7713 |
| 두 문장 | 24,301 | 0.6436 (1,617자) | 0.7872 (1,685자) | 0.6223 | 0.7553 |
| 세 문장 | 17,031 | 0.7074 (2,353자) | 0.8298 (2,414자) | 0.6383 | 0.7234 |
| 두 문장, 한 문장 겹침 | 40,769 | 0.6596 (1,668자) | 0.7660 (1,748자) | 0.6383 | 0.7394 |
| 초록 통째(제목 포함) | 5,183 | 0.8830 (8,167자) | 0.9096 (8,246자) | 0.5585 | 0.6117 |

- top-5에서는 초록 통째가 가장 높지만 붙인 글이 8,000자를 넘는다(한 문장 chunk의 9배쯤). 1,500자로 맞추면 초록 통째가 두 검색기 모두 가장 낮다.
- 제목 붙이기: BM25 한 문장 chunk 1,500자에서 0.6064가 0.6596이 된다. 750자에서는 0.5319가 0.5106으로 내린다. 예산이 작으면 제목이 글자를 먹는다. bge-small 3,000자에서는 0.8032가 0.8564가 된다.
- `pytest`는 이 폴더의 테스트 33개가 모두 통과한다. `results/chunk_scifact.csv`가 없으면 SciFact 테스트는 건너뛴다.

## 더 읽기
- 블로그 글: 「모델을 다시 학습하지 않고 새 문서로 답하게 하려면?」, 「문서 한 편을 RAG에 넣으면 답이 적힌 문장은 어디서 빠질까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- 다음에 읽을 글: 「질문과 가까운 문서는 어떤 거리로 골라야 할까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020: https://arxiv.org/abs/2005.11401
- Wadden et al., "Fact or Fiction: Verifying Scientific Claims"(SciFact), EMNLP 2020: https://arxiv.org/abs/2004.14974
- RAG 모델 설정(n_docs 5, retrieval_vector_size 768): https://huggingface.co/facebook/rag-sequence-nq/blob/main/config.json
- RAG의 Wikipedia index: https://huggingface.co/datasets/facebook/wiki_dpr
- LangChain text splitter(chunk_size, chunk_overlap): https://python.langchain.com/docs/concepts/text_splitters/
- LlamaIndex node parser(SentenceSplitter): https://docs.llamaindex.ai/en/stable/module_guides/loading/node_parsers/modules/
