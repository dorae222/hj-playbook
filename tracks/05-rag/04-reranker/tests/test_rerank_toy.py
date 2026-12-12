"""「Qwen3 Embedding과 Reranker」 글과 멀티모달 embedding 글의 reranker 숫자를 지킨다."""

from __future__ import annotations

import math

import pytest
import rerank_toy as rt
from rerank import model_calls, rerank_run, rerank_top, yes_probability


def test_embedding_cosine_table() -> None:
    # 글의 표: A 0.987, C 0.933, B 0.851, D 0.373
    emb = rt.embed_scores()
    assert {k: round(v, 3) for k, v in emb.items()} == {
        "A": 0.987,
        "B": 0.851,
        "C": 0.933,
        "D": 0.373,
    }
    assert rt.ranking(emb) == ["A", "C", "B", "D"]


def test_reranker_scores() -> None:
    # 글의 출력: A 0.982, B 0.076, C 0.731, D 0.002, 순위는 cosine과 같은 A > C > B > D
    rr = rt.rerank_scores()
    assert {k: round(v, 3) for k, v in rr.items()} == {
        "A": 0.982,
        "B": 0.076,
        "C": 0.731,
        "D": 0.002,
    }
    assert rt.ranking(rr) == rt.ranking(rt.embed_scores())


@pytest.mark.parametrize(("y", "n"), [(3.0, -1.0), (-1.0, 1.5), (0.3, 0.3)])
def test_log_softmax_equals_sigmoid(y: float, n: float) -> None:
    # Qwen3-Reranker 카드의 log_softmax 식과 Qwen3-VL 논문의 sigmoid(yes - no)가 같은 값
    log_softmax_yes = y - math.log(math.exp(n) + math.exp(y))
    assert yes_probability(y, n) == pytest.approx(math.exp(log_softmax_yes))


def test_vl_reranker_sigmoid() -> None:
    # 멀티모달 글: 강아지 사진 0.993, 강아지 클립 0.881, 글 "기타 연주" 0.007
    vals = [round(v, 3) for v in rt.rerank_scores(rt.VL_LOGITS).values()]
    assert vals == [0.993, 0.881, 0.007]


def test_model_calls() -> None:
    # 글: 문서 4개 -> 1, 4, 5번 / 100만 개 -> 1, 1,000,000, 101번
    assert model_calls(4) == {"embedding": 1, "reranker": 4, "two-stage": 5}
    assert model_calls(1_000_000) == {"embedding": 1, "reranker": 1_000_000, "two-stage": 101}


def test_mteb_r_gains() -> None:
    # 글의 표: +3.98, +7.94, +7.20
    assert list(rt.gains(rt.MTEB_R).values()) == [0.0, 3.98, 7.94, 7.2]


def test_vl_tables() -> None:
    # 멀티모달 글: 평균 73.4 -> 79.2(8B), 75.2(2B), 2B는 이미지 74.8 -> 74.0, 영상 53.6 -> 53.2
    base = rt.MMEB_RETRIEVAL["Qwen3-VL-Embedding-2B"]
    small = rt.MMEB_RETRIEVAL["Qwen3-VL-Reranker-2B"]
    assert rt.MMEB_RETRIEVAL["Qwen3-VL-Reranker-8B"][0] - base[0] == pytest.approx(5.8)
    assert [round(s - b, 1) for s, b in zip(small, base, strict=True)] == [1.8, -0.8, -0.4, 4.0]
    # Table 6: distillation이 RET를 72.4 -> 78.8(+6.4)로 올리고 CLS를 71.2 -> 61.8(-9.4)로 내린다
    (cls1, ret1), (cls2, ret2) = (
        rt.STAGES["s1 contrastive"],
        rt.STAGES["s2 reranker에서 distillation"],
    )
    assert (round(ret2 - ret1, 1), round(cls2 - cls1, 1)) == (6.4, -9.4)


def test_rerank_top_keeps_tail_and_set() -> None:
    ranked = ["a", "b", "c", "d"]
    score = {"a": 0.1, "b": 0.5, "c": 0.9, "d": 1.0}.get
    out = rerank_top(ranked, score, 3)
    assert out == ["c", "b", "a", "d"]  # d는 점수가 가장 높아도 후보 밖이라 그대로
    assert sorted(out) == sorted(ranked)
    assert rerank_top(ranked, score, 0) == ranked


def test_rerank_run_per_query() -> None:
    run = {"q1": ["a", "b"], "q2": ["c", "d"]}
    scores = {"q1": {"a": 0.0, "b": 1.0}, "q2": {"c": 1.0, "d": 0.0}}
    assert rerank_run(run, scores, 2) == {"q1": ["b", "a"], "q2": ["c", "d"]}
