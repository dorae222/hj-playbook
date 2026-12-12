"""byte 단위 BPE encoder: 실제 모델(GPT-2, Qwen3)의 vocab과 merge 표로 문장을 token id로 바꾼다.

bpe.py의 장난감과 같은 생각이고, 실제 tokenizer는 세 가지가 다르다.
1. 글자가 아니라 UTF-8 byte에서 시작한다. 처음 vocab이 byte 256개라 어떤 글자도 못 자르는 일이 없다.
   byte 256개를 눈에 보이는 글자 256개로 바꿔 적는다(공백 0x20 -> 'Ġ').
   실제 코드: https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/encoder.py#L9
2. 단어 끝 '</w>' 대신 정규식으로 먼저 조각을 낸다. 공백은 뒤 단어의 앞에 붙는다(' capital').
3. merge를 학습 순서대로 한 번씩 훑지 않고, 지금 붙어 있는 쌍 가운데 순위(rank)가 가장 높은
   쌍부터 합친다. 결과는 같고 더 빠르다.
   실제 코드: https://github.com/huggingface/tokenizers/blob/301277072263fb3830eb66eec7e47adadf76f1dc/tokenizers/src/models/bpe/word.rs#L162
줄인 것: 특수 token(<|im_end|> 같은) 처리, 캐시, offset 계산.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import regex  # 표준 re에는 \p{L}(모든 언어의 글자) 같은 Unicode 범주가 없다

# GPT-2의 조각 규칙. 출처: openai/gpt-2 src/encoder.py의 self.pat
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
# Qwen2·Qwen3의 조각 규칙. 출처: Qwen3-0.6B tokenizer.json의 pre_tokenizer.
# GPT-2와 달리 숫자를 한 자리씩 자르고(\p{N}), 대소문자 구분 없이 축약형을 뗀다.
QWEN_PATTERN = (
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"""
    r"""| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)
NUM_BYTES = 256  # byte 값의 개수 = 처음 vocab 크기


@cache
def bytes_to_unicode() -> dict[int, str]:
    """byte 0~255를 눈에 보이는 Unicode 글자 하나씩으로 바꾸는 표(GPT-2가 정한 표).

    왜: 공백, 줄바꿈, 제어 문자를 vocab 파일에 그대로 적으면 읽기 어렵고 깨진다.
    눈에 보이는 byte(188개)는 자기 글자 그대로, 나머지 68개는 256번 글자부터 차례로 준다.
    """
    visible = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    table = {b: chr(b) for b in visible}
    extra = 0
    for b in range(NUM_BYTES):
        if b not in table:
            table[b] = chr(NUM_BYTES + extra)
            extra += 1
    return table


@dataclass
class ByteBPE:
    """vocab(token -> id)과 merge 순위표로 문장을 자르는 encoder."""

    vocab: dict[str, int]
    ranks: dict[tuple[str, str], int]  # merge 쌍 -> 순위(작을수록 먼저 학습한 쌍)
    pattern: regex.Pattern
    nfc: bool = False  # Qwen3는 자르기 전에 Unicode NFC 정규화를 한다

    @classmethod
    def from_folder(cls, folder: Path, pattern: str, nfc: bool = False) -> ByteBPE:
        """모델 폴더의 vocab.json과 merges.txt로 만든다."""
        vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        lines = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()
        # 첫 줄 '#version: 0.2'만 주석이다(GPT-2 파일). '#'으로 시작하는 줄을 모두 버리면
        # '# #'(# 두 개를 합치는 규칙) 같은 진짜 merge 8개까지 잃는다.
        if lines and lines[0].startswith("#version"):
            lines = lines[1:]
        merges = [tuple(line.split(" ")) for line in lines if line]
        ranks = {pair: rank for rank, pair in enumerate(merges)}
        return cls(vocab, ranks, regex.compile(pattern), nfc)

    def pieces(self, text: str) -> list[str]:
        """정규식으로 자른 조각을 byte 글자로 바꿔 돌려준다. ' capital' -> 'Ġcapital'"""
        if self.nfc:
            text = unicodedata.normalize("NFC", text)
        table = bytes_to_unicode()
        return [
            "".join(table[b] for b in piece.encode("utf-8")) for piece in self.pattern.findall(text)
        ]

    def bpe(self, piece: str) -> list[str]:
        """조각 하나를 merge 순위대로 합친다. 순위표에 있는 쌍이 없을 때 멈춘다."""
        symbols = list(piece)
        while len(symbols) > 1:
            pairs = list(zip(symbols, symbols[1:], strict=False))
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            merged: list[str] = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return symbols

    def tokenize(self, text: str) -> list[str]:
        """문장 -> token 문자열 목록."""
        return [tok for piece in self.pieces(text) for tok in self.bpe(piece)]

    def encode(self, text: str) -> list[int]:
        """문장 -> token id 목록."""
        return [self.vocab[tok] for tok in self.tokenize(text)]

    def decode(self, ids: list[int]) -> str:
        """token id 목록 -> 문장. byte 글자를 byte로 되돌린 뒤 UTF-8로 읽는다."""
        inverse_vocab = {i: t for t, i in self.vocab.items()}
        inverse_bytes = {c: b for b, c in bytes_to_unicode().items()}
        data = bytes(inverse_bytes[c] for i in ids for c in inverse_vocab[i])
        return data.decode("utf-8", errors="replace")
