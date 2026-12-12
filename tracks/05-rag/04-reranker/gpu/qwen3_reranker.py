"""[GPU 24GB] Qwen3-Reranker-0.6B로 SciFact dev의 앞 단계 상위 100개를 다시 매긴다.

CPU의 MiniLM(MS MARCO로 학습)은 SciFact에서 BM25 순위는 올리지만 dense와 hybrid 순위는 내린다.
과제 설명(instruction)을 함께 읽는 LLM reranker는 어떤지, 같은 후보로 잰다.

모델과 코드
- Qwen/Qwen3-Reranker-0.6B (Apache 2.0, 28 layer, hidden 1024):
  https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473
- prompt(system 문장, <Instruct>/<Query>/<Document>, assistant 자리의 빈 think)와 점수 계산은
  모델 카드의 transformers 예를 따른다. 마지막 위치의 logit에서 "yes", "no" 두 개만 꺼내
  log_softmax 뒤 yes 쪽을 exp한다(rerank.yes_probability와 같은 식).
- 논문: Zhang et al., "Qwen3 Embedding", 2025. https://arxiv.org/abs/2506.05176

줄인 것
- 질문과 문서를 합친 부분은 MAX_LEN token에서 자른다. SciFact 초록은 대부분 이 안에 든다.
  # 실제: 모델 카드 예의 최대 길이는 8192 token이다.

실행(트랙 폴더에서, 먼저 CPU로 `python 04-reranker/run.py scifact`를 돌려 후보 파일을 만든다):
  python 04-reranker/gpu/qwen3_reranker.py
출력: results/qwen3_reranker_depth.csv, results/qwen3_reranker_scifact.csv, logs/<날짜>-qwen3-reranker.log
"""

from __future__ import annotations

import csv
import datetime
import json
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

LESSON = Path(__file__).resolve().parents[1]
TRACK = LESSON.parent
sys.path[:0] = [
    str(LESSON),
    str(TRACK / "shared"),
    str(TRACK / "01-bm25"),
    str(TRACK / "03-hybrid-search"),
]

from rerank_scifact import cached_scores, depth_rows, summary_rows  # noqa: E402
from scifact import data_dir, load_corpus, load_queries, qrels  # noqa: E402

MODEL = "Qwen/Qwen3-Reranker-0.6B"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
# MTEB SciFact 과제 설명. 02의 Qwen3-Embedding과 같은 문장
TASK = "Given a scientific claim, retrieve documents that support or refute the claim"
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
MAX_LEN = 512  # token, prompt 앞뒤를 뺀 질문 + 문서 부분
BATCH = 32
BYTES_PER_GIB = 1024**3
NAME = "Qwen3-Reranker-0.6B"


class Scorer:
    """(질문, 문서) 짝 목록 -> yes 확률 목록."""

    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16
        ).cuda()
        self.model.eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.pre = self.tok.encode(PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(SUFFIX, add_special_tokens=False)

    def ids(self, query: str, doc: str) -> list[int]:
        body = f"<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {doc}"
        mid = self.tok.encode(body, add_special_tokens=False)[:MAX_LEN]
        return self.pre + mid + self.suf

    @torch.no_grad()
    def __call__(self, pairs: list[tuple[str, str]]) -> list[float]:
        seqs = [self.ids(q, d) for q, d in pairs]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))  # 길이가 비슷한 것끼리 묶는다
        out = [0.0] * len(seqs)
        for s in range(0, len(order), BATCH):
            idx = order[s : s + BATCH]
            batch = self.tok.pad({"input_ids": [seqs[i] for i in idx]}, return_tensors="pt")
            # 마지막 위치의 logit만 만든다. 전체 위치를 만들면 batch 하나에 (b, t, 151669)라 수 GB다
            res = self.model(**batch.to(self.model.device), logits_to_keep=1)
            logits = res.logits[:, -1, :]  # (b, vocab)
            two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            p_yes = torch.log_softmax(two, dim=1)[:, 1].exp().tolist()
            for i, p in zip(idx, p_yes, strict=True):
                out[i] = p
        return out


def write_csv(out: Path, rows: list[dict]) -> None:
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(
            {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows
        )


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
    cand = json.loads((data_dir() / "rerank-candidates-dev.json").read_text())
    docs, queries = load_corpus(), load_queries()
    scorer = Scorer()
    cfg = scorer.model.config
    log(
        f"token id: yes = {scorer.yes}, no = {scorer.no} / vocab_size {cfg.vocab_size:,}, "
        f"hidden_size {cfg.hidden_size}, layer {cfg.num_hidden_layers}"
    )
    n_pairs = sum(len(v) for v in cand["pairs"].values())
    t0 = time.perf_counter()
    scores = cached_scores(
        "qwen3-reranker-0.6b-scifact-dev",
        cand["pairs"],
        scorer,
        {q.query_id: q.text for q in queries},
        {d.doc_id: d.text for d in docs},
    )
    log(f"짝 {n_pairs:,}개, {time.perf_counter() - t0:.0f}초 (bf16, batch {BATCH})")
    rel = qrels(queries)
    rows = depth_rows(cand["runs"], scores, rel, NAME)
    for r in rows:
        log("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    write_csv(LESSON / "results" / "qwen3_reranker_depth.csv", rows)
    write_csv(
        LESSON / "results" / "qwen3_reranker_scifact.csv",
        summary_rows(cand["runs"], scores, rel, NAME),
    )
    logs = LESSON / "logs"
    logs.mkdir(exist_ok=True)
    (logs / f"{datetime.date.today()}-qwen3-reranker.log").write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
