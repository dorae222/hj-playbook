# 05-rag

질문에 맞는 글을 찾아 prompt에 붙이는 RAG(retrieval-augmented generation)를 일곱 lesson으로 나눠 만든다.
01~04는 문서 순위를 만드는 법(BM25, dense embedding, hybrid, reranker)이고, 05는 무엇을 잘라 붙일지(chunking), 06은 결과를 어떻게 채점할지(평가), 07은 답이 여러 곳에 흩어진 질문(RAPTOR, GraphRAG)이다.
lesson마다 먼저 글의 작은 예제를 손으로 계산하고, 같은 코드를 공개 데이터 SciFact(질문 300개, 초록 5,183개)에 돌려 숫자를 잰다. 모든 lesson이 같은 데이터를 쓰므로 lesson끼리 숫자를 견줄 수 있다.
lesson은 블로그 글 한두 편과 짝을 이루고, 글에 나온 숫자는 테스트가 지킨다.

## 목차

- [lesson](#lesson)
- [실행 방법](#실행-방법)
- [데이터와 모델](#데이터와-모델)
- [lesson 폴더 하나의 틀](#lesson-폴더-하나의-틀)

## lesson

[00-overview.ipynb](00-overview.ipynb)는 일곱 lesson이 `results/`에 남긴 CSV를 모아 한 표와 그림으로 견준다. 순위는 BM25 0.6605 → bge-small 0.7127 → hybrid 0.7305 → hybrid + Qwen3-Reranker 0.7830(nDCG@10)으로 오르고, 같은 1,500자 예산에서 근거가 prompt에 들어간 비율은 한 문장 chunk가 0.7713으로 가장 높다.

환경의 [CPU]는 CPU만으로 모든 셀이 돈다는 뜻이다. [GPU 24GB]는 `logs/`의 기록을 새로 만들 때 24GB GPU 한 장이 필요하다는 뜻이고, 저장된 기록을 읽는 셀은 CPU에서도 돈다.

| 번호 | 배우는 것 | 노트북 | 짝이 되는 블로그 글 | 환경 |
|---|---|---|---|---|
| [01](01-bm25/) | BM25가 세는 것(idf × 빈도, k1과 b), Lucene의 idf 식, TF-IDF와 순위가 갈리는 곳, SciFact에서 단어가 겹치지 않아 놓치는 질문 | [walkthrough](01-bm25/walkthrough.ipynb) | 「BM25: 단어로 찾는 검색은 무엇을 셀까?」 | [CPU] |
| [02](02-dense-similarity/) | L2, 내적, cosine이 같은 문서를 고르는 조건(길이 1), 앞 차원 자르기(Matryoshka), int8과 binary로 줄이기 | [walkthrough](02-dense-similarity/walkthrough.ipynb) | 「질문과 가까운 문서는 어떤 거리로 골라야 할까?」, 「Voyage 3 Large의 벡터를 잘라 내고 int8로 바꿔도 같은 문서를 찾을까?」 | [CPU], Qwen3-Embedding 기록만 [GPU 24GB] |
| [03](03-hybrid-search/) | RRF(k = 60)와 min-max 가중 합, 1위가 바뀌는 alpha, k와 alpha를 train으로 고르기, 후보 수가 정하는 reranker의 상한 | [walkthrough](03-hybrid-search/walkthrough.ipynb) | 「Hybrid Search를 문서 5개로 계산해 보기: BM25, Dense, RRF, Reranking」 | [CPU] |
| [04](04-reranker/) | bi-encoder와 cross-encoder, yes 확률 = sigmoid(yes − no), InfoNCE와 false negative, reranker가 순위를 내리는 경우 | [walkthrough](04-reranker/walkthrough.ipynb) | 「Qwen3 Embedding과 Reranker: 같은 LLM으로 가까움을 어떻게 다르게 측정할까?」, 「글, 이미지, 영상을 한 벡터 공간에서 찾으려면 무엇을 학습할까?」 | [CPU], Qwen3-Reranker 기록만 [GPU 24GB] |
| [05](05-chunking/) | RAG-Sequence의 확률 식, chunk 크기·겹침·제목, top-k와 글자 예산 중 무엇을 맞춰 견줄지 | [walkthrough](05-chunking/walkthrough.ipynb) | 「모델을 다시 학습하지 않고 새 문서로 답하게 하려면?」, 「문서 한 편을 RAG에 넣으면 답이 적힌 문장은 어디서 빠질까?」 | [CPU] |
| [06](06-rag-evaluation/) | ARES의 세 축(Context Relevance, Answer Faithfulness, Answer Relevance), weak·strong negative, Self-RAG의 검색 판단과 점수, judge와 PPI 보정 | [walkthrough](06-rag-evaluation/walkthrough.ipynb) | 「ARES: RAG 답이 틀렸을 때 검색 탓인지 생성 탓인지 어떻게 가를까?」, 「Self-RAG: 검색한 문서가 답을 흐리지 않게 하려면 모델은 무엇을 판단해야 할까?」 | [CPU] |
| [07](07-graphrag-raptor/) | RAPTOR tree(GMM 묶음과 요약 노드, collapsed tree와 tree traversal), GraphRAG의 knowledge graph와 Leiden community, map-reduce 답 | [walkthrough](07-graphrag-raptor/walkthrough.ipynb) | 「RAPTOR: 답이 여러 chunk에 흩어진 질문은 무엇을 검색해야 할까?」, 「GraphRAG: 문서 전체를 묻는 질문에 답하려면 매번 원문을 전부 읽어야 할까?」 | [CPU] |

글은 모두 [blog.dorae222.com](https://blog.dorae222.com)에 있다. 글과 코드의 숫자가 다르면 글이 기준이다.

뒤 lesson은 앞 lesson의 코드와 캐시를 가져다 쓴다(03은 01의 BM25와 02의 벡터, 04는 03의 hybrid 후보, 05~07은 02의 bge-small 문장 벡터). 순서대로 읽는 것을 권한다.

## 실행 방법

이 트랙은 저장소 기본 묶음(core)에 더해 PyTorch, sentence-transformers, scikit-learn 같은 패키지가 필요하다. 묶음 이름은 `rag`이고, 고정한 버전은 [DEPENDENCIES.md](DEPENDENCIES.md)에 있다.
그 묶음이 루트 `pyproject.toml`에 들어가기 전에는 아래처럼 설치한다.

```bash
uv sync                                    # 저장소 기본 묶음(core), Python 3.12
uv pip install torch==2.15.0 transformers==5.27.1 sentence-transformers==6.3.0 \
  scikit-learn==1.10.0 huggingface_hub==2.7.0 graspologic-native==1.3.1 tiktoken==0.14.0
```

- `uv sync`를 다시 하면 `uv pip install`로 넣은 것이 지워진다. 그때는 두 번째 줄을 다시 돌린다.
- lesson README의 명령은 묶음이 루트에 들어간 뒤의 꼴(`uv run --group rag ...`)로 적었다. 그 전에는 `--group rag`를 빼고 `uv run ...`으로 돌린다.
- Linux에서 GPU 없이 쓰면 `uv pip install`에 `--index-url https://download.pytorch.org/whl/cpu`를 붙여 CPU용 torch를 받는다.

전체 테스트와 검사는 저장소 루트에서 돌린다. 저장소의 `make test`는 `projects/`만 돌리므로 트랙은 경로를 준다.

```bash
uv run pytest tracks/05-rag                 # 7 lesson + 트랙 비교, 테스트 189개
uv run ruff check && uv run ruff format --check
uv run jupyter lab tracks/05-rag/00-overview.ipynb   # 일곱 lesson 비교(CSV만 읽어 몇 초)
make nb P=tracks/05-rag                     # 노트북 8개를 다시 실행해 출력까지 저장
```

lesson 하나는 그 폴더에서 돌린다.

```bash
cd tracks/05-rag/03-hybrid-search
uv run python run.py toy              # 글의 예제를 그대로 찍는다. 옵션은 lesson README의 '돌리기'
uv run python run.py scifact          # SciFact에서 재고 results/*.csv를 쓴다
uv run pytest                         # 글의 숫자를 지키는 테스트
uv run python -m solutions.check      # exercises.md 답 확인
uv run jupyter lab walkthrough.ipynb
```

- 처음 SciFact를 쓰는 lesson은 데이터를 받고, 처음 모델을 쓰는 lesson은 벡터와 점수를 만들어 `.data/cache/`에 둔다. CPU에서 bge-small 벡터는 약 2분, 04의 MiniLM 점수는 약 8분 걸린다. 다음부터는 캐시를 읽는다.
- 02와 04의 `gpu/` 스크립트는 24GB GPU 한 장에서 돌린다. 돌린 결과는 `logs/`와 `results/`에 있어, 노트북과 테스트는 GPU 없이 기록을 읽는다.

## 데이터와 모델

| 무엇 | 크기 | 라이선스 | 받는 곳 |
|---|---|---|---|
| SciFact(claim, 근거 표시, 초록) | 압축 3.1MB | claim CC BY 4.0, 초록 ODC-By 1.0 | `shared/scifact.py`가 처음 쓸 때 트랙 폴더의 `.data/`에 받는다(MD5 확인) |
| bge-small-en-v1.5 | 약 130MB | MIT | 02~07이 Hugging Face에서 받는다 |
| ms-marco-MiniLM-L6-v2 | 약 90MB | Apache 2.0 | 04 |
| all-mpnet-base-v2 | 약 420MB | Apache 2.0 | 07의 GraphRAG 예제 |
| Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | 각 약 1.2GB | Apache 2.0 | 02·04의 `gpu/` 스크립트만 |

데이터와 캐시는 저장소에 넣지 않는다(`.gitignore`의 `.data/`). 다른 곳에 두려면 환경 변수 `RAG_DATA_DIR`에 폴더를 적는다. SciFact dev(질문 300개)를 채점에, train(질문 809개)을 03의 손잡이 고르기에, 근거 문장이 표시된 dev 질문 188개를 05~07에 쓴다.

## lesson 폴더 하나의 틀

| 파일 | 하는 일 |
|---|---|
| `README.md` | 배우는 것, 준비, 돌리기, 코드 읽는 순서, 바꿔 보기, 예상 결과, 더 읽기 |
| 손계산 모듈(`bm25.py`, `similarity.py`, `hybrid.py` …) | 글의 식을 numpy로. 파일 머리에 실제 코드·논문 링크와 줄인 것, 함수 하나가 40줄을 넘지 않는다 |
| `*_toy.py` | 글의 작은 예제(문서 다섯 개, 벡터 몇 개)와 논문 표 |
| `*_scifact.py` | 같은 코드를 SciFact에 돌리는 실험 |
| `gpu/` | 24GB GPU 한 장에서 돌린 실험(02, 04만). 결과는 `logs/`와 `results/` |
| `run.py` | 명령줄 실행. `toy`, `scifact` 같은 모드와 값을 바꾸는 옵션 |
| `results/` | 실험 결과 CSV. 노트북과 00-overview가 읽는다 |
| `tests/` | 글의 숫자와 성질. assert마다 글의 어느 숫자를 지키는지 주석이 있다 |
| `walkthrough.ipynb` | 손으로 → SciFact에서 → 비교 → 정리 → 더 해 볼 것. 셀마다 "이 셀에서 볼 것"과 "결과 읽기"가 있다 |
| `exercises.md`, `solutions/` | 과제 세 개와 답, 답을 확인하는 `check.py` |

트랙 폴더의 `shared/`는 SciFact 읽기(`scifact.py`), 지표(`eval_metrics.py`, BEIR와 같은 nDCG@10과 recall@k), embedding 캐시(`encoders.py`), lesson 결과 모으기(`track_results.py`)를 맡는다. `conftest.py`는 `shared/`와 모든 lesson 폴더를 import 경로에 넣고, `tests/`는 lesson끼리 맞아야 하는 숫자(같은 순위는 어느 lesson에서나 같은 값)를 지킨다. 모듈 이름은 트랙 안에서 겹치지 않는다.
