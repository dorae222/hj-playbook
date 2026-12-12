"""lesson 08 실행: 학습 루프 한 바퀴를 손계산과 PyTorch로, 계산 그래프, 언어 모델 loss, GPU 기록.

python run.py                       # 글의 예제(lr 0.1, 200 epoch)
python run.py --lr 0.3 --epochs 50  # learning rate와 epoch 수를 바꾼다
python run.py --model qwen3         # Qwen3-0.6B의 HF loss와 numpy loss를 맞춰 본다(CPU)
python real_step.py --model tiny    # 작은 Qwen3로 학습 한 step을 재기(CPU)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # track 폴더의 real_model

import real_model  # noqa: E402
import train_step  # noqa: E402
from autograd_graph import backward_order, first_loss, walk  # noqa: E402
from lm_loss import (  # noqa: E402
    E_TOY,
    H_TOY,
    TARGETS,
    cross_entropy,
    head_step,
    hf_vs_numpy_loss,
    lm_logits,
    softmax,
)
from step_log import parse  # noqa: E402

SHOW = (1, 2, 5, 10, 20, 50, 100, 200)  # 글의 표에 있는 epoch


def show_first_batch() -> None:
    """첫 batch 한 바퀴: PyTorch와 손계산."""
    t = train_step.first_batch()
    h = train_step.hand_step(
        train_step.X[:2], train_step.Y[:2], train_step.W0, train_step.B0, train_step.LR
    )
    print(f"== 1. 첫 batch 한 바퀴 (lr {train_step.LR}) ==")
    print(f"pred {t['pred']}  loss {t['loss']:.4f}  grad_fn {t['grad_fns']}")
    print(f"backward 뒤 weight.grad {t['grad_w']}  bias.grad {t['grad_b']:.1f}")
    print(f"step 뒤 weight {t['w'].round(4)}  bias {t['b']:.4f}  zero_grad 뒤 {t['grad_after']}")
    print(f"손계산 grad {h.grad_w} {h.grad_b:.1f}, step 뒤 {h.w} {h.b:.1f}")


def show_training(epochs: int) -> None:
    """zero_grad 있음과 없음의 batch gradient, epoch별 평균 loss."""
    on, off = train_step.train(epochs), train_step.train(epochs, zero_grad=False)
    print("\n== 2. zero_grad()를 빼면: epoch 1의 batch별 weight.grad ==")
    for name, hist in (("있음", on), ("없음", off)):
        print(f"  {name}: " + "  ".join(str(np.round(g[0], 4).tolist()) for g in hist[0]["grads"]))
    print(f"\n== 3. epoch마다 평균 loss (lr {train_step.LR}) ==")
    for e in (e for e in SHOW if e <= epochs):
        a, b = on[e - 1], off[e - 1]
        w = np.round(a["w"], 4).tolist()
        print(f"  epoch {e:>3}  있음 {a['loss']:.6f} w {w} b {a['b']:.4f}  없음 {b['loss']:.4f}")


def show_graph_and_lm() -> None:
    """계산 그래프와 backward 순서, 언어 모델 loss 한 step."""
    model, _, _, loss = first_loss()
    names = {id(model.weight): "weight", id(model.bias): "bias"}
    print("\n== 4. loss.grad_fn에서 next_functions 따라가기 ==")
    print("\n".join("  " + line for line in walk(loss.grad_fn, names)))
    print("  backward 순서:", " -> ".join(backward_order(model, loss)))
    logits = lm_logits(H_TOY, E_TOY)
    p = softmax(logits)[np.arange(3), TARGETS]
    before, after, new_e = head_step(1.0)
    print("\n== 5. 언어 모델 loss: '나는 밥을 먹었다'의 다음 token ==")
    print(f"  정답 확률 {p.round(3)}  -log {(-np.log(p)).round(3)}  평균 loss {before:.3f}")
    p_new = softmax(lm_logits(H_TOY, new_e))[np.arange(3), TARGETS]
    print(
        f"  LM head만 lr 1.0으로 한 step: loss {before:.3f} -> {after:.3f}, 정답 확률 {p_new.round(3)}"
    )
    print(f"  (모든 token을 1/5로 두면 log 5 = {cross_entropy(np.zeros((1, 5)), TARGETS[:1]):.3f})")


def show_gpu_log() -> None:
    """GPU에서 Qwen3-0.6B 한 step을 잰 기록."""
    log = parse()
    print(f"\n== 6. GPU 기록: {log.header.lstrip('# ')} ==")
    print(
        f"  parameter {log.num_params:,}개, weight {log.weights_mib:,.1f} MiB, token {log.num_tokens}"
    )
    print("  " + ", ".join(f"{k} {v} ms" for k, v in log.ms.items()))
    print(
        f"  gradient {log.grad_mib:,.1f} MiB, AdamW {log.adam_mib:,.1f} MiB, 최대 {log.peak_mib:,.1f}"
    )
    print(f"  loss {log.loss_before} -> {log.loss_after}")


def show_real() -> None:
    """Qwen3-0.6B: HF의 loss와 numpy의 한 칸 민 cross-entropy."""
    folder = real_model.find_local(real_model.QWEN3)
    if folder is None:
        print("Qwen3-0.6B 파일이 없어 건너뜀: python ../real_model.py --download")
        return
    model, tok = real_model.load_hf_model(folder), real_model.load_hf_tokenizer(folder)
    ids = tok("The cat sat down", return_tensors="pt").input_ids
    hf, ours = hf_vs_numpy_loss(model, ids)
    print(
        f"\n== 7. Qwen3 'The cat sat down': HF loss {hf:.4f}, numpy {ours:.4f} (문제 {ids.shape[1] - 1}개) =="
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lr", type=float, default=train_step.LR, help="SGD learning rate")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--model", choices=["qwen3"], help="실제 모델로 확인")
    args = parser.parse_args()
    train_step.LR = args.lr  # 왜 모듈 값을 바꾸나: train()과 first_batch()가 이 값을 읽는다
    show_first_batch()
    show_training(args.epochs)
    show_graph_and_lm()
    show_gpu_log()
    if args.model:
        show_real()


if __name__ == "__main__":
    main()
