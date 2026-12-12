"""「Voyage 3 Large의 벡터를 잘라 내고 int8로 바꿔도 같은 문서를 찾을까?」의 숫자를 지킨다."""

from __future__ import annotations

import numpy as np
import pytest
from compress import index_size_text, same_bits, to_bits, to_int8, truncate, vector_bytes
from dense_toy import N_DOCS_INDEX, SHRINK_KEEP, SIZE_ROWS, VOYAGE_REPORTED, shrink_unit
from similarity import cosine, names_in_order

Q, DOCS = shrink_unit()
NAMES = list(DOCS)
MAT = np.stack([DOCS[n] for n in NAMES])
Q4, M4 = truncate(Q, SHRINK_KEEP), truncate(MAT, SHRINK_KEEP)


def test_full_and_truncated_cosine() -> None:
    # 글: 8차원 A 0.987, B 0.851, C 0.933, D 0.373 / 앞 4차원 A 0.986, B 0.913, C 0.947, D 0.408
    full, short = cosine(Q, MAT), cosine(Q4, M4)
    assert full == pytest.approx([0.987, 0.851, 0.933, 0.373], abs=5e-4)
    assert short == pytest.approx([0.986, 0.913, 0.947, 0.408], abs=5e-4)
    assert names_in_order(full, NAMES) == names_in_order(short, NAMES) == "ACBD"


def test_gap_between_a_and_b_shrinks() -> None:
    # 글: A와 B의 차이가 0.136에서 0.073으로 줄었다
    full, short = cosine(Q, MAT), cosine(Q4, M4)
    assert round(full[0] - full[1], 3) == 0.136
    assert round(short[0] - short[1], 3) == 0.073


def test_truncated_lengths() -> None:
    # 글: 잘라 낸 뒤 길이 A 0.962, B 0.962, C 0.973, D 0.674, 질문 0.968
    assert np.linalg.norm(M4, axis=1) == pytest.approx([0.962, 0.962, 0.973, 0.674], abs=5e-4)
    assert np.linalg.norm(Q4) == pytest.approx(0.968, abs=5e-4)
    assert np.linalg.norm(truncate(MAT, SHRINK_KEEP, renormalize=True), axis=1) == pytest.approx(
        1.0
    )


def test_int8_values_and_cosine() -> None:
    # 글: 질문 [90, 67, 45, 22], A [98, 49, 49, 24], B [98, 73, 0, 0], C [58, 87, 58, 29], D [0, 38, 0, 77]
    assert to_int8(Q4).tolist() == [90, 67, 45, 22]
    assert to_int8(M4).tolist() == [
        [98, 49, 49, 24],
        [98, 73, 0, 0],
        [58, 87, 58, 29],
        [0, 38, 0, 77],
    ]
    # 글: int8 cosine A 0.986, B 0.913, C 0.946, D 0.402, float32와의 차이 최댓값 0.0064
    s8 = cosine(to_int8(Q4).astype(float), to_int8(M4).astype(float))
    assert s8 == pytest.approx([0.986, 0.913, 0.946, 0.402], abs=5e-4)
    assert round(float(np.max(np.abs(s8 - cosine(Q4, M4)))), 4) == 0.0064


@pytest.mark.parametrize(
    ("n_dim", "q_bits", "same"),
    [
        (8, "11111010", [8, 2, 7, 3]),  # 글: 8차원이면 B 2개, D 3개로 B와 D가 뒤집힌다
        (4, "1111", [4, 2, 4, 2]),  # 글: 4차원이면 A와 C, B와 D가 같은 점수
    ],
)
def test_binary_same_bits(n_dim: int, q_bits: str, same: list[int]) -> None:
    qb = to_bits(Q[:n_dim])
    assert "".join(map(str, qb)) == q_bits
    assert same_bits(qb, to_bits(MAT[:, :n_dim])).tolist() == same


def test_size_table() -> None:
    # 글의 표: 16,384 byte 16.38 GB, 12,288 byte 12.29 GB, 8,192 byte 8.19 GB,
    # 4,096 byte 4.10 GB, 1,024 byte 1.02 GB, 64 byte 64 MB
    want = [
        (16_384, "16.38 GB"),
        (12_288, "12.29 GB"),
        (8_192, "8.19 GB"),
        (4_096, "4.10 GB"),
        (1_024, "1.02 GB"),
        (64, "64 MB"),
    ]
    got = []
    for _, dim, dtype in SIZE_ROWS:
        b = vector_bytes(dim, dtype)
        got.append((b, index_size_text(b * N_DOCS_INDEX)))
    assert got == want


def test_size_ratios() -> None:
    # 글: 2048 float32 -> 1024 int8은 8분의 1, 3072 float32 -> 512 binary는 192분의 1
    assert vector_bytes(2048, "float32") / vector_bytes(1024, "int8") == 8
    assert vector_bytes(3072, "float32") / vector_bytes(512, "binary") == 192
    assert vector_bytes(8, "float32") / vector_bytes(4, "int8") == 8  # 예제 32 byte -> 4 byte


def test_voyage_reported_values() -> None:
    # 글의 발표값 표: -0.31%, +9.44%, +1.16%
    assert [v for *_, v in VOYAGE_REPORTED] == [-0.31, 9.44, 1.16]
