"""00-overview가 보여 주는 트랙 전체 비교 표를 지킨다.

lesson마다의 숫자는 그 lesson의 테스트가 지킨다. 여기서는 lesson끼리 맞아야 하는 값(같은 순위가
여러 lesson에 나올 때 같은 값인지)과 00-overview의 결론에 쓰는 대소 관계를 본다.
"""

from __future__ import annotations

import pytest
import track_results as tr

pytestmark = pytest.mark.skipif(
    not (tr.TRACK_DIR / "07-graphrag-raptor" / "results" / "raptor_scifact.csv").exists(),
    reason="lesson의 results/*.csv가 없다(각 lesson의 run.py를 먼저 돌린다)",
)


def test_every_lesson_left_results():
    files = tr.result_files()
    # 00-overview 1절: 일곱 lesson이 모두 결과 CSV를 남겼고, 모두 25개다.
    assert set(files["lesson"]) == {lesson.folder for lesson in tr.LESSONS}
    assert len(files) == 25
    assert (files["rows"] > 0).all()


def test_same_ranking_has_same_numbers_in_every_lesson():
    rows = tr.ranking_rows()
    repeated = tr.repeated_methods(rows).set_index("method")
    # BM25는 01·03·04, bge-small은 02·03·04, min-max top은 03·04에 나오고, 값은 한 가지씩이다.
    assert repeated.loc["BM25", "lessons"] == 3
    assert repeated.loc["bge-small cosine", "lessons"] == 3
    assert repeated.loc["min-max top alpha=0.7 (train)", "lessons"] == 2
    assert (repeated[list(tr.RANK_METRICS)] == 1).all().all()
    table = tr.ranking_table().set_index("method")
    # 01 글의 BM25 nDCG@10 0.6605, 02의 bge-small 0.7127, 03의 min-max top 0.7305.
    assert table.loc["BM25", "ndcg@10"] == pytest.approx(0.6605)
    assert table.loc["bge-small cosine", "ndcg@10"] == pytest.approx(0.7127)
    assert table.loc["min-max top alpha=0.7 (train)", "ndcg@10"] == pytest.approx(0.7305)


def test_ranking_order_across_the_track():
    table = tr.ranking_table()
    best = table.iloc[-1]
    # 00-overview 2절: 가장 높은 순위는 hybrid 후보에 Qwen3-Reranker(GPU 기록) 0.7830이다.
    assert best["method"] == "min-max top alpha=0.7 + Qwen3-Reranker-0.6B top100"
    assert best["ndcg@10"] == pytest.approx(0.7830)
    assert best["run"] == "GPU 기록"
    cpu = table[table["run"] == "CPU"].set_index("method")["ndcg@10"]
    # CPU만으로는 reranker 없는 min-max top(0.7305)이 가장 높다. MiniLM은 dense 후보를 내린다.
    assert cpu.idxmax() == "min-max top alpha=0.7 (train)"
    assert cpu["bge-small cosine + MiniLM-L6 top100"] < cpu["bge-small cosine"]


def test_rerankers_stay_under_the_candidate_ceiling():
    ceil = tr.reranker_ceiling().set_index("base")
    rerankers = ["MiniLM-L6", "Qwen3-Reranker-0.6B"]
    # 03 글의 상한: 후보 100개를 완벽하게 다시 놓은 값(BM25 0.8878, hybrid 0.9687)을 넘지 못한다.
    assert (ceil[rerankers].max(axis=1) <= ceil["oracle_ndcg@10"]).all()
    assert ceil.loc["BM25", "oracle_ndcg@10"] == pytest.approx(0.8878)
    assert ceil.loc["min-max top alpha=0.7", "oracle_ndcg@10"] == pytest.approx(0.9687)
    # 04 글: Qwen3-Reranker는 세 후보 모두를 올리고, hybrid 후보에서 0.7830이다.
    assert (ceil["Qwen3-Reranker-0.6B"] > ceil["base_ndcg@10"]).all()
    assert ceil.loc["min-max top alpha=0.7", "Qwen3-Reranker-0.6B"] == pytest.approx(0.7830)


def test_vector_size_keeps_more_with_matryoshka():
    rows = tr.vector_size_rows().set_index(["model", "method"])["kept"]
    # 02 글: 64차원에서 bge-small은 처음 값의 71%, Qwen3-Embedding-0.6B는 79%를 지킨다.
    assert rows["bge-small", "float32 64"] == pytest.approx(0.71, abs=0.005)
    assert rows["Qwen3-Embedding", "float32 64"] == pytest.approx(0.79, abs=0.005)


def test_chunking_and_tree_share_the_sentence_index():
    rows = tr.evidence_rows().set_index(["lesson", "index"])
    hit = rows["evidence_hit"]
    # 05의 한 문장 chunk와 07의 "문장만" index는 같은 것이라 1,500자 evidence_hit이 0.7713으로 같다.
    assert hit["05-chunking", "sent1"] == hit["07-graphrag-raptor", "sentences only"]
    assert hit["05-chunking", "sent1"] == pytest.approx(0.7713)
    # 07 글의 결론: 요약 없이 이은 묶음만 넣으면 0.6543으로 가장 낮다.
    assert hit.idxmin() == ("07-graphrag-raptor", "clusters only")
    # 같은 예산 비교: 모두 1,500자 안에 붙였다.
    assert (rows["chars"] <= tr.BUDGET).all()


def test_ppi_interval_covers_the_true_relevance():
    rows = tr.judge_rows()
    # 06 글: judge 점수만 보면 실제 CR(0.378, 0.410)보다 부풀고, PPI 95% 구간은 모두 실제 값을 품는다.
    assert (rows["judge_cr"] > rows["true_cr"]).all()
    assert rows["covers"].all()
    true_cr = rows.drop_duplicates("system").set_index("system")["true_cr"]
    assert true_cr["BM25"] == pytest.approx(0.378, abs=5e-4)
    assert true_cr["bge-small cosine"] == pytest.approx(0.410, abs=5e-4)
