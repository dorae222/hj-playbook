# 02. 질문과 가까운 벡터: 거리 세 가지와 벡터 줄이기

## 배우는 것
- L2 거리, 내적, cosine 유사도는 벡터 길이가 다르면 서로 다른 문서를 고른다는 것. 글의 예제에서 L2는 A, 내적은 B, cosine은 C를 1위로 고른다.
- 길이를 1로 맞추면 L2² = 2 - 2cos, 내적 = cos라서 세 순위가 같아진다는 것. SciFact에서 bge-small 벡터를 정규화하면 세 방법의 nDCG@10이 모두 0.7127이다.
- 벡터 하나의 크기는 차원 x 비트 / 8이라는 것. 2048차원 float32에서 1024차원 int8로 가면 8분의 1이다.
- 앞 차원 자르기는 Matryoshka로 학습한 모델에서만 순위를 잘 지킨다는 것. 64차원에서 bge-small은 처음 값의 71%, Qwen3-Embedding-0.6B는 79%를 지킨다.
- int8은 범위를 맞추고 되돌려 쓰면 거의 잃지 않지만, 칸 번호끼리 바로 내적하면 0.6591로 떨어진다는 것. binary는 같은 byte의 float32 자르기보다 순위를 훨씬 잘 지킨다.

## 준비
- 앞 lesson: `01-bm25`. SciFact 데이터와 nDCG@10, recall@k를 그대로 쓴다.
- 실행 환경: [CPU]. Qwen3-Embedding 실험(`gpu/`)만 [GPU 24GB]이고, GPU가 없으면 노트북이 `logs/`와 `results/`의 기록을 읽는다.
- bge-small-en-v1.5(MIT, 약 130MB)는 처음 쓸 때 Hugging Face에서 받는다. SciFact 벡터는 CPU로 약 2분 걸려 만들고 `.data/cache/`에 둔다.
- 파일
  - `similarity.py`: L2 거리, 내적, cosine, 질문 여러 개의 점수 행렬, 각도.
  - `compress.py`: 앞 차원 자르기, int8 두 가지(x127, 범위 맞춤)와 되돌리기, binary와 같은 비트 수, 크기 계산.
  - `dense_toy.py`: 두 글의 예제 벡터, 크기 표, voyage-3-large 발표값.
  - `dense_scifact.py`: bge-small로 SciFact를 벡터로 바꾸고, 거리 6가지와 압축 8가지를 채점한다.
  - `gpu/qwen3_embedding_mrl.py`: Qwen3-Embedding-0.6B로 같은 압축 실험.
  - `run.py`: 명령줄 실행.

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/05-rag/02-dense-similarity
uv run --group rag python run.py distance        # 2차원 예제: 세 거리의 순위
uv run --group rag python run.py shrink          # 8차원 예제: 앞 4차원, int8, binary
uv run --group rag python run.py sizes           # 벡터 하나와 100만 개의 크기
uv run --group rag python run.py scifact         # bge-small로 SciFact -> results/dense_*.csv
uv run --group rag pytest                        # 글의 숫자를 지키는 테스트
uv run --group rag python -m solutions.check     # 과제 답 확인
uv run --group rag jupyter lab walkthrough.ipynb
# [GPU 24GB] 트랙 폴더에서: python 02-dense-similarity/gpu/qwen3_embedding_mrl.py
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `similarity.py` `l2_distance`, `inner_product`, `cosine` | 세 식이 길이를 어떻게 다루는지 |
| 2 | `similarity.py` `score_matrix` | L2를 ‖q‖² - 2q·d + ‖d‖²로 펼쳐 행렬곱 한 번으로 내는 곳 |
| 3 | `compress.py` `truncate` | 앞 차원만 남기고, 원하면 길이를 다시 맞추는 곳 |
| 4 | `compress.py` `to_int8`, `to_int8_calibrated`, `dequantize_int8` | 고정 배율과 차원별 범위, 칸의 가운데로 되돌리기 |
| 5 | `compress.py` `to_bits`, `same_bits` | 부호만 남기고, 같은 비트 수를 -1/+1 내적으로 세는 곳 |
| 6 | `dense_scifact.py` `compress_rows` | 같은 벡터를 여덟 가지로 줄여 채점하는 차례 |
| 7 | `gpu/qwen3_embedding_mrl.py` `last_token_pool`, `encode` | LLM 기반 embedding의 마지막 token pooling과 질문 instruction |

## 바꿔 보기
1. `dense_toy.DIST_DOCS`의 B를 (1, 3)으로 줄이면 내적 순위는 어떻게 될까? 방향은 그대로이므로 cosine 순위는 바뀌지 않는다(`exercises.md` 과제 1).
2. `dense_scifact.DIMS`에 32, 16을 더해 bge-small이 어디서 무너지는지 본다.
3. `compress.INT8_SCALE`을 127에서 500으로 올리면 어떻게 될까? bge-small 벡터의 값은 거의 -0.5~0.5 안에 있다.

## 예상 결과
`run.py distance`의 첫 표.

```
== 길이를 맞추기 전
A  길이 2.2361  L2 1.4142  내적  4.0000  cos 0.8000
B  길이 6.3246  L2 5.0000  내적 10.0000  cos 0.7071
C  길이 4.1231  L2 2.0000  내적  9.0000  cos 0.9762
L2 순서: ACB  내적 순서: BCA  cosine 순서: CAB
```

- 길이를 1로 맞추면 세 순서 모두 CAB이고 L2²은 0.4000, 0.5858, 0.0476(= 2 - 2cos)이다. 각도는 A 36.9도, B 45.0도, C 12.5도다.
- `run.py shrink`: 8차원 cosine A 0.987, B 0.851, C 0.933, D 0.373, 앞 4차원 A 0.986, B 0.913, C 0.947, D 0.408. int8 질문 [90, 67, 45, 22]. binary 4차원에서 A와 C가 4/4로 같다.
- `run.py sizes`: 4096차원 float32 16,384 byte(100만 개 16.38 GB)부터 512차원 binary 64 byte(64 MB)까지.
- `run.py scifact`(bge-small, 정규화한 cosine): nDCG@10 0.7127, recall@10 0.8362, recall@100 0.9417. 앞 256, 128, 64차원은 0.6880, 0.6215, 0.5069. int8 x127 0.7097, 범위 맞춘 칸 번호 내적 0.6591, 되돌린 cosine 0.7127, binary 0.6218.
- Qwen3-Embedding-0.6B(24GB GPU 한 장, 인코딩 71초): 1024차원 0.7021, 64차원 0.5562, 32차원 0.4444, int8 0.7032, binary 0.6825.
- `pytest`는 이 폴더의 테스트 19개가 모두 통과한다.

## 더 읽기
- 블로그 글: 「질문과 가까운 문서는 어떤 거리로 골라야 할까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- 블로그 글: 「Voyage 3 Large의 벡터를 잘라 내고 int8로 바꿔도 같은 문서를 찾을까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- 같이 읽을 글: 「NV-Embed v2: LLM의 token 벡터를 문장 벡터 하나로 어떻게 모을까?」, 「EmbeddingGemma로 문서를 기기 안에 저장하면 벡터는 몇 차원이면 될까?」, 「Gemini Embedding 001의 벡터를 잘라 받으면 길이를 다시 맞춰야 할까?」, 「embedding 차원 수는 pgvector에서 무엇을 바꿀까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Kusupati et al., "Matryoshka Representation Learning", NeurIPS 2022: https://arxiv.org/abs/2205.13147
- Zhang et al., "Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models", 2025: https://arxiv.org/abs/2506.05176
- Xiao et al., "C-Pack: Packed Resources For General Chinese Embeddings", 2023(BGE): https://arxiv.org/abs/2309.07597
- 모델(revision 고정)
  - bge-small-en-v1.5: https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
  - Qwen3-Embedding-0.6B: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
- pgvector 연산자(`<->`, `<#>`, `<=>`): https://github.com/pgvector/pgvector/blob/v0.8.1/README.md#querying
- sentence-transformers int8 양자화: https://github.com/UKPLab/sentence-transformers/blob/v6.3.0/sentence_transformers/util/quantization.py#L548
- Voyage AI, "voyage-3-large", 2025-01-07: https://blog.voyageai.com/2025/01/07/voyage-3-large/
- Voyage AI 문서, "Flexible Dimensions and Quantization": https://docs.voyageai.com/docs/flexible-dimensions-and-quantization
