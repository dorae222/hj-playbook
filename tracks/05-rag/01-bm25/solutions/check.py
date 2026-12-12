"""01-bm25 과제의 답을 코드로 확인한다. lesson 폴더에서 `python -m solutions.check`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "shared")]  # 이 lesson과 공용 폴더

from bm25 import BM25Index, rank_of, tokenize  # noqa: E402
from bm25_toy import DOC_NAMES, QUERY, toy_docs  # noqa: E402

# 과제 1에서 D6에 넣을 "고양이" 빈도. 한 번부터 아주 긴 문서까지.
D6_FREQS = (1, 3, 10, 100)
# 과제 2: 끝의 s를 떼지 않는 짧은 단어 길이. "is", "has"처럼 짧은 단어는 그대로 둔다.
MIN_STEM_LEN = 4
# 과제 3: "고양이"를 두 번 적은 질문.
DOUBLE_QUERY = ("고양이", "고양이", "사료", "추천")


def d6_rank(freq: int) -> tuple[float, int]:
    """'고양이'만 freq번 나오는 D6을 더했을 때 D6의 점수와 순위."""
    docs = [*toy_docs(), ["고양이"] * freq]
    scores = BM25Index(docs).scores(QUERY)
    return float(scores[-1]), rank_of(scores, [*DOC_NAMES, "D6"])["D6"]


def check_d6() -> None:
    """과제 1: 빈도를 아무리 늘려도 D6은 1위가 되지 못한다."""
    for f in D6_FREQS:
        score, rank = d6_rank(f)
        print(f"과제 1: D6 고양이 x{f:<3} → 점수 {score:.2f}, {rank}위")
        assert rank > 1


def strip_s(word: str) -> str:
    """아주 단순한 어미 자르기: ies -> y, 끝의 s(ss 제외)를 뗀다."""
    if len(word) < MIN_STEM_LEN:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def stem_tokenize(text: str) -> list[str]:
    return [strip_s(w) for w in tokenize(text)]


def check_stemming() -> None:
    """과제 2: SciFact에서 끝의 s를 떼면 nDCG@10과 recall@100이 어떻게 바뀌나."""
    from bm25_scifact import bm25_run, build_index
    from encoders import top_k
    from eval_metrics import evaluate
    from scifact import load_corpus, load_queries, qrels

    docs, queries = load_corpus(), load_queries()
    base = evaluate(bm25_run(build_index(docs), docs, queries), qrels(queries))
    index = BM25Index([stem_tokenize(d.text) for d in docs])
    ids = [d.doc_id for d in docs]
    mat = np.stack([index.scores(stem_tokenize(q.text)) for q in queries])
    run = dict(zip([q.query_id for q in queries], top_k(mat, ids, 100), strict=True))
    stem = evaluate(run, qrels(queries))
    for k in base:
        print(f"과제 2: {k:<10} 그대로 {base[k]:.4f} → s 떼기 {stem[k]:.4f}")
    assert stem["ndcg@10"] > base["ndcg@10"]  # answers.md: 0.6605 -> 0.6729
    assert stem["recall@100"] > base["recall@100"]  # answers.md: 0.8859 -> 0.9052


def check_double_query() -> None:
    """과제 3: 질문의 같은 단어를 두 번 세면 D2가 D3을 넘는다."""
    from bm25_toy import toy_index

    index = toy_index()
    once = index.scores(DOUBLE_QUERY)  # 이 구현은 한 번만 센다
    twice = sum(index.term_scores(w) for w in DOUBLE_QUERY)
    print("과제 3: 한 번만 셈", rank_of(once, DOC_NAMES), np.round(once, 2))
    print("과제 3: 두 번 셈  ", rank_of(twice, DOC_NAMES), np.round(twice, 2))
    assert rank_of(once, DOC_NAMES)["D2"] == 3
    assert rank_of(twice, DOC_NAMES)["D2"] == 2


if __name__ == "__main__":
    check_d6()
    check_double_query()
    check_stemming()
