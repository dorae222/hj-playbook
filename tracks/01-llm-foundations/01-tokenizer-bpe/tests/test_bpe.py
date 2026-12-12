"""장난감 BPE(bpe.py)가 글 'BPE를 손으로 따라가기'의 숫자를 그대로 내는지 지킨다."""

from bpe import (
    CORPUS,
    NUM_MERGES,
    count_symbols,
    encode_word,
    learn_bpe,
    merge_symbols,
    to_symbols,
    token_ids,
)


def _learn():
    return learn_bpe(CORPUS, NUM_MERGES)


def test_initial_state():
    words = {to_symbols(w): f for w, f in CORPUS.items()}
    symbols = sorted({s for sym in words for s in sym})
    # 글: 처음 vocab은 글자 10개와 </w> 하나, 모두 11개
    assert len(symbols) == 11
    # 글: 처음 상태의 symbol은 빈도를 곱해 95개(low 4×5 + lower 6×2 + newest 7×6 + widest 7×3)
    assert count_symbols(words) == 95


def test_merge_order_and_counts():
    steps, _, _ = _learn()
    got = [("+".join(s.pair), s.count) for s in steps]
    # 글의 merge 표 10줄: 고른 쌍과 빈도
    assert got == [
        ("e+s", 9),
        ("es+t", 9),
        ("est+</w>", 9),
        ("l+o", 7),
        ("lo+w", 7),
        ("n+e", 6),
        ("ne+w", 6),
        ("new+est</w>", 6),
        ("low+</w>", 5),
        ("w+i", 3),
    ]


def test_symbol_count_and_vocab_size_per_step():
    steps, vocab, _ = _learn()
    # 글의 표: merge마다 줄어드는 symbol 수(95 -> 28)
    assert [s.num_symbols for s in steps] == [86, 77, 68, 61, 54, 48, 42, 36, 31, 28]
    # 글: vocab이 11에서 하나씩 늘어 21이 된다
    assert [s.vocab_size for s in steps] == list(range(12, 22))
    assert len(vocab) == 21


def test_tie_goes_to_first_counted_pair():
    steps, _, _ = _learn()
    # 글: 첫 merge에서 e+s, s+t, t+</w>가 모두 9로 같다. 먼저 센 e+s를 고른다
    assert steps[0].pair == ("e", "s")
    # 글: 6번째에서 n+e, e+w, w+est</w>가 모두 6이다. n+e를 고른다
    assert steps[5].pair == ("n", "e")


def test_unseen_words():
    steps, vocab, _ = _learn()
    merges = [s.pair for s in steps]
    lowest = encode_word("lowest", merges)
    # 글: 말뭉치에 없는 lowest는 low + est</w>, id [15, 13]
    assert lowest == ["low", "est</w>"]
    assert token_ids(lowest, vocab) == [15, 13]
    # 글: newer는 new e r </w> 4개, wider는 wi d e r </w> 5개
    assert encode_word("newer", merges) == ["new", "e", "r", "</w>"]
    assert len(encode_word("wider", merges)) == 5


def test_merge_does_not_overlap():
    # 'aaa'에서 (a, a)를 합치면 왼쪽부터 한 번만 합쳐 aa + a가 된다(겹쳐 두 번 세지 않는다)
    assert merge_symbols(("a", "a", "a"), ("a", "a")) == ("aa", "a")
