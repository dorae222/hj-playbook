"""real_step.py가 남긴 log를 읽어 숫자로 바꾼다. 노트북과 테스트가 GPU 기록을 다시 쓰는 데 쓴다.

log 한 줄의 꼴(real_step.report):
    forward+loss       62.5 ms  loss 3.9132, GPU 할당 2,453.4 MiB
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"
GPU_LOG = LOG_DIR / "2026-12-13-qwen3-train-step-gpu.log"
PHASES = ("forward+loss", "backward", "step", "zero_grad")
NUM = r"([\d,]+\.?\d*)"  # 1,234.5 꼴


def _num(text: str) -> float:
    return float(text.replace(",", ""))


@dataclass
class StepLog:
    """log 하나의 값. 메모리는 MiB, 시간은 ms."""

    header: str
    num_params: int
    weights_mib: float
    num_tokens: int
    ms: dict[str, float] = field(default_factory=dict)
    gpu_mib: dict[str, float] = field(default_factory=dict)  # 단계가 끝난 뒤의 GPU 할당
    grad_mib: float = 0.0
    adam_mib: float = 0.0
    loss_before: float = 0.0
    loss_after: float = 0.0
    peak_mib: float | None = None


def parse(path: Path = GPU_LOG) -> StepLog:
    """log 파일을 StepLog로. 정해진 줄 꼴이 아니면 ValueError."""
    text = path.read_text()
    first = text.splitlines()[0]
    m = re.search(rf"parameter {NUM}개, weight {NUM} MiB", text)
    t = re.search(r"입력 token (\d+)개", text)
    if not (m and t):
        raise ValueError(f"real_step.py의 log 꼴이 아니다: {path.name}")
    log = StepLog(first, int(_num(m[1])), _num(m[2]), int(t[1]))
    for phase in PHASES:
        row = re.search(rf"^{re.escape(phase)}\s+{NUM} ms(.*)$", text, re.M)
        log.ms[phase] = _num(row[1])
        gpu = re.search(rf"GPU 할당 {NUM} MiB", row[2])
        if gpu:
            log.gpu_mib[phase] = _num(gpu[1])
    log.grad_mib = _num(re.search(rf"gradient {NUM} MiB", text)[1])
    log.adam_mib = _num(re.search(rf"AdamW 상태 {NUM} MiB", text)[1])
    loss = re.search(r"loss: step 전 ([\d.]+) -> step 뒤 ([\d.]+)", text)
    log.loss_before, log.loss_after = float(loss[1]), float(loss[2])
    peak = re.search(rf"GPU 최대 할당 {NUM} MiB", text)
    log.peak_mib = _num(peak[1]) if peak else None
    return log
