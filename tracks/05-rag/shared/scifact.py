"""SciFact를 받아 풀고, 검색 실습에 쓰는 꼴(문서, 질문, 정답 문서, 근거 문장)로 읽는다.

데이터
- SciFact(Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020):
  https://arxiv.org/abs/2004.14974, 코드와 데이터 안내 https://github.com/allenai/scifact/tree/68b98a56d93e0f9da0d2aab4e6c3294699a0f72e
- 받는 파일: https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz (3,115,079 byte)
- 라이선스: claim과 근거 표시(claims_*.jsonl)는 CC BY 4.0, 초록(corpus.jsonl)은 ODC-By 1.0
  (저장소 LICENSE.md). 저장소에는 넣지 않고 `.data/`에 받는다.

줄인 것
- BEIR가 쓰는 SciFact test(질문 300개)는 원본의 claims_dev.jsonl과 같은 질문이다. 여기서는 원본을
  직접 읽고, 정답 문서는 `cited_doc_ids`로 둔다(질문 300개, 짝 339개로 BEIR의 qrels와 수가 같다).
- 근거 문장(`evidence`)은 질문 188개에만 있다. chunking lesson은 이 188개로 "답이 적힌 문장이
  prompt에 들어갔나"를 센다.
"""

from __future__ import annotations

import hashlib
import json
import os
import ssl
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
# 받은 파일이 2021-01-26에 올라온 그 파일인지 확인하는 값. S3의 ETag와 같다.
MD5 = "cb7da4d8609e30f2c7483b61aa447f7e"
# 트랙 폴더 아래 `.data/`. 다른 곳에 두려면 환경 변수 RAG_DATA_DIR을 쓴다.
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / ".data"


def data_dir() -> Path:
    """데이터와 캐시를 두는 폴더. RAG_DATA_DIR이 있으면 그것을 쓴다."""
    return Path(os.environ.get("RAG_DATA_DIR", DEFAULT_DATA_DIR))


@dataclass(frozen=True)
class Doc:
    """초록 하나. sentences는 원본이 나눠 둔 문장 목록이다(평균 8.9문장)."""

    doc_id: str
    title: str
    sentences: tuple[str, ...]

    @property
    def text(self) -> str:
        """제목과 초록을 한 줄로 이은 글. 검색 모델에 넣는 문서 글이다."""
        return self.title + " " + " ".join(self.sentences)


@dataclass(frozen=True)
class Query:
    """claim 하나와 정답.

    relevant: 정답 문서 id(cited_doc_ids). 하나 이상.
    evidence: 정답 문서 id -> 근거 문장 번호 묶음들. 묶음 하나가 있으면 그 문서가 claim을 뒷받침하거나
              반박한다. 근거가 없는 질문(112개)은 빈 dict다.
    """

    query_id: str
    text: str
    relevant: frozenset[str]
    evidence: dict[str, tuple[tuple[int, ...], ...]]


def _fetch(url: str, path: Path) -> None:
    """url을 path로 받는다. certifi가 있으면 그 인증서 묶음을 쓴다(macOS의 python.org 빌드 대비)."""
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    with urllib.request.urlopen(url, context=context) as resp:
        path.write_bytes(resp.read())


def download(target: Path | None = None) -> Path:
    """압축 파일을 받아(이미 있으면 건너뜀) MD5를 확인하고 푼다. 풀린 `data/` 폴더를 돌려준다."""
    root = target or data_dir()
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "scifact-data.tar.gz"
    if not archive.exists():
        _fetch(URL, archive)  # 3.1MB
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != MD5:
        raise RuntimeError(f"SciFact 압축 파일의 MD5가 다르다: {digest}")
    out = root / "scifact"
    if not (out / "data" / "corpus.jsonl").exists():
        with tarfile.open(archive) as tar:
            tar.extractall(out, filter="data")  # 압축 밖으로 나가는 경로를 막는다
    return out / "data"


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_corpus(folder: Path | None = None) -> list[Doc]:
    """corpus.jsonl의 초록 5,183개를 파일 순서대로 읽는다."""
    folder = folder or download()
    rows = _read_jsonl(folder / "corpus.jsonl")
    return [Doc(str(r["doc_id"]), r["title"], tuple(r["abstract"])) for r in rows]


def load_queries(folder: Path | None = None, split: str = "dev") -> list[Query]:
    """claims_<split>.jsonl을 읽는다. 정답이 있는 split은 train과 dev뿐이다(test는 정답이 없다)."""
    folder = folder or download()
    out = []
    for r in _read_jsonl(folder / f"claims_{split}.jsonl"):
        evidence = {
            doc: tuple(tuple(s["sentences"]) for s in sets) for doc, sets in r["evidence"].items()
        }
        relevant = frozenset(str(d) for d in r["cited_doc_ids"])
        out.append(Query(str(r["id"]), r["claim"], relevant, evidence))
    return out


def qrels(queries: list[Query]) -> dict[str, set[str]]:
    """질문 id -> 정답 문서 id 집합. 평가 함수가 받는 꼴이다."""
    return {q.query_id: set(q.relevant) for q in queries}
