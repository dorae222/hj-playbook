"""[GPU 24GB] Qwen3-Embedding-0.6B로 SciFact를 찾고, 앞 차원만 남겨도 순위가 남는지 잰다.

bge-small(Matryoshka로 학습하지 않음)은 앞 64차원만 남기면 nDCG@10이 0.71에서 0.51로 떨어진다.
Qwen3-Embedding은 Matryoshka로 학습해 32~1024차원 출력을 지원한다고 모델 카드에 적혀 있다.
같은 실험을 두 모델에 돌려 "자를 수 있게 학습했는가"가 차이를 만드는지 본다.

모델과 코드
- Qwen/Qwen3-Embedding-0.6B (Apache 2.0, 1024차원, last-token pooling):
  https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
- 질문 instruction 꼴 "Instruct: {task}\\nQuery:{질문}"과 last-token pooling은 모델 카드의 transformers 예를 따른다.
- 논문: Zhang et al., "Qwen3 Embedding", 2025. https://arxiv.org/abs/2506.05176

줄인 것
- 문서는 앞 MAX_LEN token만 쓴다. SciFact 초록은 대부분 이 안에 든다.
  # 실제: 모델의 최대 길이는 32K token이다.

실행(트랙 폴더에서): python 02-dense-similarity/gpu/qwen3_embedding_mrl.py
출력: results/qwen3_embedding_mrl.csv, logs/<날짜>-qwen3-embedding-mrl.log
"""

from __future__ import annotations

import csv
import datetime
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModel, AutoTokenizer

LESSON = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LESSON), str(LESSON.parent / "shared")]

from compress import (  # noqa: E402
    dequantize_int8,
    int8_ranges,
    same_bits,
    to_bits,
    to_int8_calibrated,
    truncate,
    vector_bytes,
)
from eval_metrics import evaluate  # noqa: E402
from scifact import load_corpus, load_queries, qrels  # noqa: E402
from similarity import score_matrix  # noqa: E402

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
# MTEB SciFact 과제 설명(질문 쪽에만 붙인다)
TASK = "Given a scientific claim, retrieve documents that support or refute the claim"
MAX_LEN = 512  # token
BATCH = 32
DIMS = (1024, 512, 256, 128, 64, 32)  # 모델 카드가 지원한다고 적은 범위 안
DEPTH = 100
BYTES_PER_GIB = 1024**3


def last_token_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """왼쪽 padding이면 마지막 위치, 아니면 문장마다 마지막 실제 token. (b, t, h) -> (b, h)."""
    if bool(mask[:, -1].all()):
        return hidden[:, -1]
    last = mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


@torch.no_grad()
def encode(model, tok, texts: list[str]) -> np.ndarray:
    """texts -> (n, 1024) float32, 길이 1로 맞춘 값."""
    out = []
    for i in range(0, len(texts), BATCH):
        batch = tok(
            texts[i : i + BATCH],
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(model.device)
        h = model(**batch).last_hidden_state
        out.append(F.normalize(last_token_pool(h, batch["attention_mask"]).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def score_rows(q: np.ndarray, d: np.ndarray, docs, queries) -> list[dict]:
    """차원 자르기 6행 + int8(되돌려 cosine) + binary."""
    ids = [x.doc_id for x in docs]
    rel = qrels(queries)

    def run(scores: np.ndarray) -> dict:
        order = np.argsort(-scores, axis=1, kind="stable")[:, :DEPTH]
        ranked = {x.query_id: [ids[j] for j in row] for x, row in zip(queries, order, strict=True)}
        return evaluate(ranked, rel)

    rows = []
    for dim in DIMS:
        s = score_matrix("cosine", truncate(q, dim), truncate(d, dim))
        rows.append({"method": f"float32 {dim}", "bytes": vector_bytes(dim, "float32"), **run(s)})
    lo, step = int8_ranges(d)
    deq = dequantize_int8(to_int8_calibrated(d, lo, step), lo, step)
    rows.append(
        {
            "method": "int8 1024 dequantized",
            "bytes": vector_bytes(1024, "int8"),
            **run(score_matrix("cosine", q, deq)),
        }
    )
    bits = same_bits(to_bits(q), to_bits(d)).astype(np.float32)
    rows.append({"method": "binary 1024", "bytes": vector_bytes(1024, "binary"), **run(bits)})
    return rows


def main() -> None:
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    mem = torch.cuda.get_device_properties(0).total_memory / BYTES_PER_GIB
    log(
        f"날짜 {datetime.date.today()} / {round(mem)}GB GPU 1장 / torch {torch.__version__} / "
        f"transformers {transformers.__version__}"
    )
    docs, queries = load_corpus(), load_queries()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda()
    model.eval()
    t0 = time.perf_counter()
    d = encode(model, tok, [x.text for x in docs])
    q = encode(model, tok, [f"Instruct: {TASK}\nQuery:{x.text}" for x in queries])
    log(f"문서 {d.shape}, 질문 {q.shape}, 인코딩 {time.perf_counter() - t0:.0f}초")
    rows = score_rows(q, d, docs, queries)
    for r in rows:
        log("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    out = LESSON / "results" / "qwen3_embedding_mrl.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(
            {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows
        )
    logs = LESSON / "logs"
    logs.mkdir(exist_ok=True)
    (logs / f"{datetime.date.today()}-qwen3-embedding-mrl.log").write_text(
        "\n".join(log_lines) + "\n"
    )


if __name__ == "__main__":
    main()
