"""lesson 07 실행: LM head의 예제와 sampling 표를 찍고, 실제 Qwen3의 LM head와 분포로 확인한다.

python run.py                                   # 글의 예제
python run.py --temperature 0.5 --top-p 0.9     # 표 맨 아래에 내 설정 한 줄을 더한다
python run.py --top-k 2 --top-p 0.6             # top-k와 top-p를 함께(HF 순서)
python run.py --model qwen3                     # 실제 LM head와 generation_config
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # track 폴더의 real_model

import real_model  # noqa: E402
from lm_head import (  # noqa: E402
    ANSWERS,
    E_TOY,
    GPT2_HEAD,
    H_TOY,
    INPUTS,
    QWEN3_HEAD,
    QWEN25_05B_HEAD,
    VOCAB,
    W_CLS,
    dot_terms,
    lm_logits,
    logits_bytes,
    softmax,
)
from sampling import DRAW_SETTINGS, LOGITS, TOKENS, Setting, draw_counts, kept, shape  # noqa: E402

PROMPT_TOKENS = 1_000  # 글에서 logits 메모리를 잰 prompt 길이


def show_head() -> None:
    """마지막 위치의 내적, 세 위치의 logits 행렬, 분류 head."""
    print("== 1. '먹었다' 위치의 hidden state와 LM head의 행마다 내적 ==")
    h = H_TOY[-1]
    for word, row in zip(VOCAB, E_TOY, strict=True):
        print(f"  {word:<5} {dot_terms(h, row)}")
    p = softmax(lm_logits(h, E_TOY))
    print("확률", " ".join(f"{w} {q:.3f}" for w, q in zip(VOCAB, p, strict=True)))
    print(f"확률 비 <eos>/나는 = {p[0] / p[1]:.3f} (e^2 = {np.exp(2):.3f})")
    print("\n== 2. 세 위치의 logits [3, 5] ==")
    logits = lm_logits(H_TOY, E_TOY)
    print(logits)
    for i, (inp, ans) in enumerate(zip(INPUTS, ANSWERS, strict=True)):
        q = softmax(logits[i])
        print(f"  {inp} 다음: 가장 높은 {VOCAB[q.argmax()]} {q.max():.3f}, 정답 {ans}")
    z = W_CLS @ h
    print(f"\n== 3. 분류 head [2, 4]: logits {z}, 확률 {softmax(z).round(3)} ==")


def show_sizes() -> None:
    """실제 모델의 head 크기와 logits 메모리."""
    print("\n== 4. LM head 크기와 prompt 1,000 token의 logits(float32) ==")
    for m in (GPT2_HEAD, QWEN25_05B_HEAD, QWEN3_HEAD):
        full = logits_bytes(PROMPT_TOKENS, m.vocab) / 1e6
        last = logits_bytes(1, m.vocab) / 1e6
        print(
            f"{m.name:<13} {m.head:>12,}개 ({m.share:.1%})  모든 위치 {full:.1f} MB, 마지막 {last:.2f} MB"
        )


def row(name: str, s: Setting) -> None:
    """설정 하나의 확률 한 줄."""
    q = shape(LOGITS, s)
    print(f"{name:<22}" + "".join(f"{x:8.3f}" for x in q) + f"   남은 token {kept(q)}개")


def show_sampling(mine: Setting) -> None:
    """글의 [1]~[4] 표와 내 설정 한 줄."""
    print("\n== 5. 분포 고치기 ==", " ".join(TOKENS))
    for t in (0.5, 1.0, 2.0):
        row(f"T = {t}", Setting(t))
    row("top-k = 2", Setting(top_k=2))
    for p in (0.8, 0.9):
        row(f"top-p = {p}", Setting(top_p=p))
    for t in (0.5, 1.0, 2.0):
        row(f"T = {t}, top-p = 0.9", Setting(t, top_p=0.9))
    row("내 설정", mine)
    print("\n== 6. 10,000번 뽑은 횟수 (seed 0) ==")
    names = ["greedy", "T = 1", "T = 0.5", "T = 2", "T = 1, top-k = 2", "T = 1, top-p = 0.9"]
    for name, counts in zip(names, draw_counts(LOGITS, DRAW_SETTINGS), strict=True):
        print(f"{name:<20}" + "".join(f"{c:8d}" for c in counts))


def show_real(mine: Setting) -> None:
    """실제 Qwen3: numpy LM head와 HF logits, 다음 token 분포에 sampling 설정."""
    from real_lm_head import (
        SENTENCE,
        generation_setting,
        numpy_logits,
        run_with_norm_input,
        top_tokens,
    )

    folder = real_model.find_local(real_model.QWEN3)
    if folder is None:
        print("Qwen3-0.6B 파일이 없어 건너뜀: python ../real_model.py --download")
        return
    model, tok = real_model.load_hf_model(folder), real_model.load_hf_tokenizer(folder)
    x, hf = run_with_norm_input(model, tok(SENTENCE, return_tensors="pt").input_ids)
    norm_w = real_model.load_tensor(folder, "model.norm.weight").astype(np.float64)
    embed = real_model.load_tensor(folder, "model.embed_tokens.weight").astype(np.float64)
    ours = numpy_logits(x, norm_w, embed)
    print(f"\n== 7. Qwen3 '{SENTENCE}': numpy와 HF logits 차이 {np.abs(ours - hf).max():.1e} ==")
    for text, z, p in top_tokens(hf[-1], tok):
        print(f"  {text!r:<8} logit {z:6.2f}  확률 {p:.3f}")
    gen = generation_setting(folder)
    for name, s in (("generation_config", gen), ("T 1, 자르지 않음", Setting()), ("내 설정", mine)):
        print(f"{name:<18} {s}  남은 token {kept(shape(hf[-1], s)):,}개")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--model", choices=["qwen3"], help="실제 모델로 확인")
    args = parser.parse_args()
    mine = Setting(args.temperature, args.top_k, args.top_p)
    show_head()
    show_sizes()
    show_sampling(mine)
    if args.model:
        show_real(mine)


if __name__ == "__main__":
    main()
