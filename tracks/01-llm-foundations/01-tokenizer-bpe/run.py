"""lesson 01 실행: 장난감 BPE를 학습해 merge 표를 찍고, 실제 tokenizer로 문장을 자른다.

python run.py                              # 글의 말뭉치, merge 10번
python run.py --merges 4 --word lowest     # merge 4번만 배웠을 때 lowest는?
python run.py --text "토크나이저" --model qwen3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # track 폴더의 real_model

import real_model  # noqa: E402
from bpe import CORPUS, encode_word, learn_bpe, token_ids  # noqa: E402
from byte_bpe import GPT2_PATTERN, QWEN_PATTERN, ByteBPE  # noqa: E402


def show_toy(num_merges: int, word: str) -> None:
    """merge 표와 word를 자른 결과를 찍는다."""
    steps, vocab, _ = learn_bpe(CORPUS, num_merges)
    print("merge  고른 쌍            빈도  symbol 수  vocab 크기")
    for i, s in enumerate(steps, 1):
        pair = f"{s.pair[0]} + {s.pair[1]}"
        print(f"{i:5d}  {pair:<18} {s.count:4d}  {s.num_symbols:9d}  {s.vocab_size:10d}")
    tokens = encode_word(word, [s.pair for s in steps])
    print(f"'{word}' -> {tokens}  id {token_ids(tokens, vocab)}")


def show_real(text: str, model: str) -> None:
    """실제 vocab과 merge 표로 text를 자른다. 모델 파일이 없으면 알려 주고 끝낸다."""
    ref, pattern, nfc = {
        "gpt2": (real_model.GPT2, GPT2_PATTERN, False),
        "qwen3": (real_model.QWEN3, QWEN_PATTERN, True),
    }[model]
    folder = real_model.find_local(ref)
    if folder is None:
        print(f"{ref.repo} 파일이 없다: python ../real_model.py --download")
        return
    tok = ByteBPE.from_folder(folder, pattern, nfc)
    print(f"[{model}] {text!r}: 글자 {len(text)}, byte {len(text.encode())}")
    print("  token:", tok.tokenize(text))
    print("  id   :", tok.encode(text))


def main() -> None:
    parser = argparse.ArgumentParser(description="BPE 학습과 자르기")
    parser.add_argument("--merges", type=int, default=10, help="merge 횟수(글: 10)")
    parser.add_argument("--word", default="lowest", help="잘라 볼 단어")
    parser.add_argument("--text", default=None, help="실제 tokenizer로 자를 문장")
    parser.add_argument("--model", choices=["gpt2", "qwen3"], default="gpt2")
    args = parser.parse_args()
    show_toy(args.merges, args.word)
    if args.text is not None:
        show_real(args.text, args.model)


if __name__ == "__main__":
    main()
