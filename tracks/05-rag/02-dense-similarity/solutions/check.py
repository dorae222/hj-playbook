"""02-dense-similarity 과제의 답을 코드로 확인한다. lesson 폴더에서 `python -m solutions.check`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "shared"), str(HERE.parent / "01-bm25")]

from compress import same_bits, to_bits, truncate, vector_bytes  # noqa: E402
from dense_toy import DIST_DOCS, DIST_Q  # noqa: E402
from similarity import rank_by  # noqa: E402

# 과제 1: B를 t배로 늘이거나 줄인다. 방향은 그대로라 cosine 순위는 바뀌지 않는다.
B_SCALES = (0.3, 0.5, 0.85, 0.95, 2.0)  # 0.9에서는 B와 C의 내적이 9로 같다
# 과제 2: 앞 128차원만 남긴 벡터로 내적을 쓴다.
TRUNC_DIM = 128
# 과제 3: binary 384비트와 같은 크기(48 byte)의 float32 벡터는 12차원이다.
SAME_BYTES_DIM = 12


def check_scale_b() -> None:
    """과제 1: B의 길이에 따라 내적 1위가 바뀌는 경계는 t = 0.9(내적 10t와 C의 9)."""
    for t in B_SCALES:
        docs = {**DIST_DOCS, "B": DIST_DOCS["B"] * t}
        ip, cs = rank_by("ip", DIST_Q, docs), rank_by("cosine", DIST_Q, docs)
        print(f"과제 1: B x{t:<4} 내적 순서 {''.join(ip)}, cosine 순서 {''.join(cs)}")
        assert "".join(cs) == "CAB"
        assert (ip[0] == "B") == (10 * t > 9)


def scifact_vectors():
    from dense_scifact import embed_scifact
    from encoders import normalize
    from scifact import load_corpus, load_queries

    docs, queries = load_corpus(), load_queries()
    q, d = embed_scifact(docs, queries)
    return normalize(q), normalize(d), docs, queries


def check_truncate_ip(qn, dn, docs, queries) -> None:
    """과제 2: 잘라 낸 뒤 내적은 길이가 남아 cosine과 다르고, 다시 정규화하면 같아진다."""
    from dense_scifact import score_run
    from similarity import score_matrix

    q, d = truncate(qn, TRUNC_DIM), truncate(dn, TRUNC_DIM)
    ip = score_run(score_matrix("ip", q, d), docs, queries)["ndcg@10"]
    cos = score_run(score_matrix("cosine", q, d), docs, queries)["ndcg@10"]
    rq, rd = truncate(qn, TRUNC_DIM, True), truncate(dn, TRUNC_DIM, True)
    re_ip = score_run(score_matrix("ip", rq, rd), docs, queries)["ndcg@10"]
    lens = np.linalg.norm(d, axis=1)
    print(f"과제 2: 앞 {TRUNC_DIM}차원 문서 길이 {lens.min():.3f}~{lens.max():.3f}")
    print(f"과제 2: nDCG@10 내적 {ip:.4f}, cosine {cos:.4f}, 다시 정규화한 내적 {re_ip:.4f}")
    assert abs(re_ip - cos) < 1e-9


def check_same_bytes(qn, dn, docs, queries) -> None:
    """과제 3: 48 byte로 binary 384비트와 float32 12차원을 비교한다."""
    from dense_scifact import score_run
    from similarity import score_matrix

    assert vector_bytes(384, "binary") == vector_bytes(SAME_BYTES_DIM, "float32") == 48
    bits = same_bits(to_bits(qn), to_bits(dn)).astype(np.float32)
    b = score_run(bits, docs, queries)["ndcg@10"]
    f = score_run(
        score_matrix("cosine", truncate(qn, SAME_BYTES_DIM), truncate(dn, SAME_BYTES_DIM)),
        docs,
        queries,
    )["ndcg@10"]
    print(f"과제 3: 48 byte에서 nDCG@10 binary 384비트 {b:.4f}, float32 앞 12차원 {f:.4f}")
    assert b > f


if __name__ == "__main__":
    check_scale_b()
    vecs = scifact_vectors()
    check_truncate_ip(*vecs)
    check_same_bytes(*vecs)
