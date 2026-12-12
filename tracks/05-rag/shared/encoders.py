"""작은 embedding 모델로 SciFact를 벡터로 바꾸고, 한 번 만든 벡터는 `.data/cache/`에 둔다.

모델(CPU로 돈다)
- BAAI/bge-small-en-v1.5 (MIT, 33M parameter, 384차원, [CLS] pooling 뒤 Normalize):
  https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
- 질문 앞에 붙이는 instruction은 모델 카드가 짧은 질문으로 긴 문서를 찾을 때 권하는 문장이다.

줄인 것
- 정규화하지 않은 벡터를 캐시에 둔다. sentence-transformers 파이프라인의 마지막 모듈(Normalize)을 빼고
  돌린 값이다. 정규화한 벡터가 필요하면 `normalize()`로 나눈다. 둘 다 저장하면 같은 계산을 두 번 하게 된다.
- batch 크기, 최대 길이(512 token) 같은 값은 모델 기본값을 쓴다.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scifact import data_dir

BGE_SMALL = "BAAI/bge-small-en-v1.5"
BGE_SMALL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 64  # CPU에서 메모리를 크게 쓰지 않는 크기


def cache_path(name: str) -> Path:
    """캐시 파일 경로. name은 "bge-small-corpus"처럼 모델과 대상을 함께 적는다."""
    folder = data_dir() / "cache"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{name}.npy"


def load_raw_model(name: str = BGE_SMALL, revision: str = BGE_SMALL_REVISION):
    """Normalize 모듈을 뺀 sentence-transformers 모델. 출력은 pooling까지 한 벡터다."""
    from sentence_transformers import SentenceTransformer  # 무거운 import는 쓸 때만

    full = SentenceTransformer(name, revision=revision, device="cpu")
    # 마지막 모듈이 Normalize면 뺀다. bge-small은 [Transformer, Pooling, Normalize]다.
    modules = list(full)
    if type(modules[-1]).__name__ == "Normalize":
        modules = modules[:-1]
    return SentenceTransformer(modules=modules, device="cpu")


def encode_cached(texts: Sequence[str], name: str, prefix: str = "") -> np.ndarray:
    """texts를 벡터로 바꾼다. 같은 name의 캐시가 있고 행 수가 같으면 캐시를 읽는다.

    반환: (len(texts), 384) float32, 정규화하지 않은 값
    """
    path = cache_path(name)
    if path.exists():
        cached = np.load(path)
        if cached.shape[0] == len(texts):
            return cached
    model = load_raw_model()
    vecs = model.encode(
        [prefix + t for t in texts], batch_size=BATCH_SIZE, convert_to_numpy=True
    ).astype(np.float32)
    np.save(path, vecs)
    return vecs


def normalize(x: np.ndarray) -> np.ndarray:
    """행마다 길이(L2 norm)를 1로 맞춘다. shape (n, d) -> (n, d)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)  # 0벡터를 0으로 나누지 않게


def top_k(scores: np.ndarray, ids: Sequence[str], k: int) -> list[list[str]]:
    """질문마다 점수가 큰 순서로 k개의 id. scores shape (질문 수, 문서 수).

    argpartition으로 k개를 먼저 고르고 그 안에서만 정렬한다(5,183개 전체를 정렬하지 않음).
    """
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    rows = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-rows, axis=1, kind="stable")
    best = np.take_along_axis(part, order, axis=1)
    return [[ids[j] for j in row] for row in best]
