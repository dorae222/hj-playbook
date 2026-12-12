"""01 과제의 답을 코드로 확인한다. lesson 폴더에서 python solutions/check.py"""

from __future__ import annotations

import sys
from pathlib import Path

LESSON = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LESSON), str(LESSON.parent)]

import real_model  # noqa: E402
from bpe import CORPUS, encode_word, learn_bpe, token_ids  # noqa: E402
from byte_bpe import GPT2_PATTERN, QWEN_PATTERN, ByteBPE  # noqa: E402

FOUR_MERGES = 4  # 과제 1의 merge 횟수


def exercise_1() -> None:
    steps, vocab, _ = learn_bpe(CORPUS, FOUR_MERGES)
    tokens = encode_word("lowest", [s.pair for s in steps])
    # 답: lo w est</w>, id [14, 10, 13]
    assert tokens == ["lo", "w", "est</w>"]
    assert token_ids(tokens, vocab) == [14, 10, 13]
    print("과제 1:", tokens, token_ids(tokens, vocab))


def exercise_2(gpt2_dir: Path) -> None:
    good = ByteBPE.from_folder(gpt2_dir, GPT2_PATTERN)
    # 잘못된 방식: '#'으로 시작하는 줄을 모두 버린다
    lines = (gpt2_dir / "merges.txt").read_text(encoding="utf-8").splitlines()
    kept = [tuple(line.split(" ")) for line in lines if line and not line.startswith("#")]
    bad = ByteBPE(good.vocab, {p: r for r, p in enumerate(kept)}, good.pattern)
    # 답: 8개가 사라지고 '## Title'은 2개 -> 3개
    assert len(good.ranks) - len(bad.ranks) == 8
    assert (len(good.encode("## Title")), len(bad.encode("## Title"))) == (2, 3)
    print("과제 2: 사라진 merge", len(good.ranks) - len(bad.ranks), "/", bad.tokenize("## Title"))


def exercise_3(gpt2_dir: Path, qwen3_dir: Path) -> None:
    text = "2026년 12월"
    gpt2 = ByteBPE.from_folder(gpt2_dir, GPT2_PATTERN)
    qwen = ByteBPE.from_folder(qwen3_dir, QWEN_PATTERN, nfc=True)
    # 답: 둘 다 9개. GPT-2는 숫자를 두 자리씩, Qwen3는 한 자리씩 자른다
    assert gpt2.tokenize(text)[:2] == ["20", "26"]
    assert qwen.tokenize(text)[:4] == ["2", "0", "2", "6"]
    assert len(gpt2.encode(text)) == len(qwen.encode(text)) == 9
    print("과제 3: GPT-2", gpt2.tokenize(text), "/ Qwen3", qwen.tokenize(text))


def main() -> None:
    exercise_1()
    gpt2_dir = real_model.find_local(real_model.GPT2)
    qwen3_dir = real_model.find_local(real_model.QWEN3)
    if gpt2_dir is None or qwen3_dir is None:
        print("과제 2, 3: 모델 파일이 없어 건너뜀")
        return
    exercise_2(gpt2_dir)
    exercise_3(gpt2_dir, qwen3_dir)


if __name__ == "__main__":
    main()
