"""Qwen3로 학습 한 step(forward → loss → backward → step → zero_grad)을 돌리고 단계마다 잰다.

train_step.py의 장난감(parameter 3개)과 같은 다섯 줄을 parameter 6억 개짜리 모델에 그대로 쓴다.
단계마다 (1) 걸린 시간, (2) 메모리에 새로 생긴 것(gradient, optimizer 상태), (3) loss를 적는다.

- GPU(24GB 한 장): Qwen3-0.6B 실제 weight, float32. 기록은 logs/ 에 있다.
  python real_step.py --model qwen3 --device cuda --out logs/<날짜>-qwen3-train-step-gpu.log
- CPU 대안: 같은 구조의 작은 Qwen3(무작위 weight, layer 2개)를 몇 초 안에 돌린다.
  python real_step.py --model tiny

실제 코드: transformers Qwen3ForCausalLM.forward가 labels를 받으면 한 칸 밀어 cross-entropy를 낸다.
https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L443
줄인 것: 여러 batch, learning rate scheduler, mixed precision, gradient clipping.
"""

from __future__ import annotations

import argparse
import datetime as dt
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import torch

QWEN3_REPO = "Qwen/Qwen3-0.6B"
QWEN3_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"  # real_model.QWEN3와 같은 commit
LR = 1e-5  # AdamW learning rate. 첫 step에서 weight 하나가 움직이는 크기가 대략 이 값이다
SEED = 0
MIB = 2**20
GIB = 2**30
# 학습 문장. 다음 token 맞히기 문제는 문장 안의 모든 위치에서 한 번씩 생긴다.
TEXT = (
    "A training step has five lines: forward, loss, backward, step, and zero_grad. "
    "학습 한 step은 다섯 줄이다: forward, loss, backward, step, zero_grad."
)
# CPU 대안의 작은 Qwen3 구성. 모양 규칙(GQA 2:1, head_dim 고정)은 Qwen3-0.6B와 같다.
TINY = dict(
    vocab_size=1000,
    hidden_size=64,
    intermediate_size=192,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
)
TINY_SEQ_LEN = 32


@dataclass
class PhaseRecord:
    """한 단계의 기록."""

    phase: str
    seconds: float
    note: str


def tensor_mib(tensors) -> float:
    """tensor 목록이 차지하는 byte 수(MiB). None은 0으로 센다."""
    return sum(t.numel() * t.element_size() for t in tensors if t is not None) / MIB


def optimizer_state_mib(opt: torch.optim.Optimizer) -> float:
    """AdamW가 parameter마다 들고 있는 exp_avg, exp_avg_sq의 크기(MiB)."""
    return tensor_mib(v for s in opt.state.values() for v in s.values() if torch.is_tensor(v))


def build(model_name: str, device: str):
    """(model, input_ids)를 만든다. tiny는 무작위 weight, qwen3는 고정 commit의 실제 weight."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(SEED)
    if model_name == "tiny":
        model = Qwen3ForCausalLM(Qwen3Config(**TINY))
        ids = torch.randint(0, TINY["vocab_size"], (1, TINY_SEQ_LEN))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            QWEN3_REPO, revision=QWEN3_REVISION, dtype=torch.float32
        )
        tok = AutoTokenizer.from_pretrained(QWEN3_REPO, revision=QWEN3_REVISION)
        ids = tok(TEXT, return_tensors="pt").input_ids
    return model.to(device).train(), ids.to(device)


def sync(device: str) -> None:
    """GPU 일은 비동기로 돈다. 시간을 재기 전에 끝날 때까지 기다린다."""
    if device == "cuda":
        torch.cuda.synchronize()


def gpu_note(device: str) -> str:
    """GPU에 할당된 메모리(MiB). CPU면 빈 문자열."""
    if device != "cuda":
        return ""
    return f", GPU 할당 {torch.cuda.memory_allocated() / MIB:,.1f} MiB"


def timed(records: list[PhaseRecord], device: str, phase: str, fn, note_fn):
    """fn()을 한 번 돌려 걸린 시간과 note_fn(결과)를 records에 적고 결과를 돌려준다."""
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    records.append(PhaseRecord(phase, time.perf_counter() - t0, note_fn(out) + gpu_note(device)))
    return out


def one_step(model, ids, device: str) -> tuple[list[PhaseRecord], dict[str, float]]:
    """forward → loss → backward → step → zero_grad를 한 번 돌리고 단계마다 기록한다."""
    params = [p for p in model.parameters() if p.requires_grad]
    # weight decay를 빼야 첫 step의 움직임이 lr만 남는다
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    probe = model.model.layers[0].self_attn.q_proj.weight  # 움직임을 볼 weight 하나
    before = probe.detach().clone()
    records: list[PhaseRecord] = []
    # 왜 한 번 먼저 돌리나: 첫 forward에는 GPU kernel을 올리는 준비 시간이 섞여 잰 값이 커진다.
    with torch.no_grad():
        model(ids)
    grads = lambda _: f"gradient {tensor_mib(p.grad for p in params):,.1f} MiB"  # noqa: E731
    run = lambda phase, fn, note: timed(records, device, phase, fn, note)  # noqa: E731
    loss = run(
        "forward+loss", lambda: model(ids, labels=ids).loss, lambda o: f"loss {o.item():.4f}"
    )
    run("backward", loss.backward, grads)
    run("step", opt.step, lambda _: f"AdamW 상태 {optimizer_state_mib(opt):,.1f} MiB")
    run("zero_grad", opt.zero_grad, grads)
    with torch.no_grad():
        after_loss = model(ids, labels=ids).loss.item()
    moved = (probe.detach() - before).abs()
    summary = {
        "num_params": sum(p.numel() for p in params),
        "num_tokens": ids.shape[1],
        "weights_mib": tensor_mib(params),
        "loss_before": loss.item(),
        "loss_after": after_loss,
        "probe_max_move": moved.max().item(),
        "probe_mean_move": moved.mean().item(),
    }
    if device == "cuda":
        summary["peak_mib"] = torch.cuda.max_memory_allocated() / MIB
    return records, summary


def header(device: str) -> str:
    """log 첫 줄: 날짜, 장치(일반 표현), 라이브러리 버전."""
    import transformers

    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / GIB
        where = f"{round(total):d}GB GPU 한 장"
    else:
        where = "CPU"
    return (
        f"# 날짜 {dt.date.today().isoformat()}, 장치 {where}, Python {platform.python_version()}, "
        f"torch {torch.__version__}, transformers {transformers.__version__}"
    )


def report(model_name: str, device: str, records: list[PhaseRecord], summary: dict) -> str:
    """기록을 사람이 읽는 표로 만든다."""
    lines = [header(device), f"# model {model_name}, AdamW lr {LR}, seed {SEED}"]
    lines.append(f"parameter {summary['num_params']:,}개, weight {summary['weights_mib']:,.1f} MiB")
    lines.append(f"입력 token {summary['num_tokens']}개 (batch 1)")
    for r in records:
        lines.append(f"{r.phase:<13} {r.seconds * 1000:9.1f} ms  {r.note}")
    lines.append(
        f"loss: step 전 {summary['loss_before']:.4f} -> step 뒤 {summary['loss_after']:.4f}"
    )
    lines.append(
        f"layer 0 q_proj weight 움직임: 최대 {summary['probe_max_move']:.3e}, "
        f"평균 {summary['probe_mean_move']:.3e} (lr {LR:.0e})"
    )
    if "peak_mib" in summary:
        lines.append(f"GPU 최대 할당 {summary['peak_mib']:,.1f} MiB")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3 학습 한 step 재기")
    parser.add_argument("--model", choices=["tiny", "qwen3"], default="tiny")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=None, help="결과를 적을 log 파일")
    args = parser.parse_args()
    model, ids = build(args.model, args.device)
    records, summary = one_step(model, ids, args.device)
    text = report(args.model, args.device, records, summary)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
