"""BPE(byte pair encoding) 학습과 자르기를 손으로 따라갈 크기에서 구현한다.

말뭉치는 Sennrich et al.(ACL 2016) "Neural Machine Translation of Rare Words with
Subword Units"의 Algorithm 1에 든 예와 같다: low 5번, lower 2번, newest 6번, widest 3번.
https://aclanthology.org/P16-1162/

논문의 코드(subword-nmt)와 같은 방식이다.
- 단어 끝에 '</w>'를 따로 붙인 symbol로 둔다(단어 안 'est'와 끝 'est</w>'를 구분하려고).
- 가장 자주 붙어 나온 쌍 하나를 새 symbol로 합치고, 이것을 정한 횟수만큼 되풀이한다.
줄인 것: 공백으로 단어를 나누는 앞 단계, 빈도가 낮은 쌍을 자르는 기준(min_frequency).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

END = "</w>"  # 단어 끝 표시. 논문과 subword-nmt가 쓰는 이름 그대로다.
# Sennrich et al. 2016, Algorithm 1의 말뭉치(단어: 빈도).
CORPUS: dict[str, int] = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
NUM_MERGES = 10  # 글에서 손으로 따라간 merge 횟수

Symbols = tuple[str, ...]
Pair = tuple[str, str]


@dataclass(frozen=True)
class MergeStep:
    """merge 한 번의 기록."""

    pair: Pair  # 합친 두 symbol
    count: int  # 그 쌍이 말뭉치에 나온 횟수(빈도를 곱해 센 값)
    num_symbols: int  # 합친 뒤 말뭉치 전체의 symbol 수(빈도를 곱해 센 값)
    vocab_size: int  # 합친 뒤 vocab 크기


def to_symbols(word: str) -> Symbols:
    """단어를 글자 단위 symbol로 나누고 끝에 '</w>'를 붙인다. 'low' -> l o w </w>"""
    return (*word, END)


def pair_counts(words: dict[Symbols, int]) -> Counter[Pair]:
    """이웃한 두 symbol 쌍마다 등장 횟수를 센다. 단어의 빈도만큼 곱해서 더한다."""
    counts: Counter[Pair] = Counter()
    for symbols, freq in words.items():
        for pair in zip(symbols, symbols[1:], strict=False):
            counts[pair] += freq
    return counts


def merge_symbols(symbols: Symbols, pair: Pair) -> Symbols:
    """symbols 안에서 pair가 붙어 나오는 곳을 모두 하나로 합친다(왼쪽부터, 겹치지 않게)."""
    out: list[str] = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def count_symbols(words: dict[Symbols, int]) -> int:
    """말뭉치 전체의 symbol 수. 단어마다 (symbol 수 × 빈도)를 더한다."""
    return sum(len(symbols) * freq for symbols, freq in words.items())


def learn_bpe(
    corpus: dict[str, int], num_merges: int
) -> tuple[list[MergeStep], list[str], dict[Symbols, int]]:
    """merge를 num_merges번 학습한다. (기록, 최종 vocab, 최종 말뭉치 상태)를 돌려준다.

    vocab은 처음 글자들(정렬한 순서) 뒤에 merge로 생긴 symbol을 생긴 순서대로 붙인다.
    그래서 token id = vocab 안의 위치다.
    """
    words = {to_symbols(w): f for w, f in corpus.items()}
    vocab = sorted({s for symbols in words for s in symbols})
    steps: list[MergeStep] = []
    for _ in range(num_merges):
        counts = pair_counts(words)
        if not counts:
            break
        # 왜 max인가: 빈도가 같으면 먼저 센 쌍(말뭉치 앞쪽 단어의 앞쪽 쌍)을 고른다.
        # Counter는 처음 넣은 순서를 지키므로 결과가 매번 같다.
        best = max(counts, key=counts.__getitem__)
        words = {merge_symbols(s, best): f for s, f in words.items()}
        vocab.append(best[0] + best[1])
        steps.append(MergeStep(best, counts[best], count_symbols(words), len(vocab)))
    return steps, vocab, words


def encode_word(word: str, merges: list[Pair]) -> list[str]:
    """학습한 merge를 학습한 순서대로 한 번씩 적용해 단어를 token으로 자른다."""
    symbols = to_symbols(word)
    for pair in merges:
        symbols = merge_symbols(symbols, pair)
    return list(symbols)


def token_ids(tokens: list[str], vocab: list[str]) -> list[int]:
    """token 이름을 vocab 위치(id)로 바꾼다."""
    index = {t: i for i, t in enumerate(vocab)}
    return [index[t] for t in tokens]
