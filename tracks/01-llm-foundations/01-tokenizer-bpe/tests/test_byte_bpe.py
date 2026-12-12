"""byte 단위 BPE(byte_bpe.py)가 실제 tokenizer와 같은 id를 내는지, 글의 GPT-2 숫자를 지킨다."""

import json

import pytest
from byte_bpe import GPT2_PATTERN, QWEN_PATTERN, ByteBPE, bytes_to_unicode

# Qwen3와 HF tokenizer를 맞춰 볼 문장. 영어, 한국어, 숫자, 줄바꿈, 축약형, 연속 공백을 섞었다.
SENTENCES = [
    "The capital of France is",
    "토크나이저는 문장을 token으로 자른다.",
    "나는 밥을 먹었다.\n  Hello 12345 world!!",
    "I'LL see you're   here",
]


def test_bytes_to_unicode_is_one_to_one():
    table = bytes_to_unicode()
    # byte 256개가 서로 다른 글자 256개로 간다(되돌릴 수 있어야 한다)
    assert len(table) == 256
    assert len(set(table.values())) == 256
    # 공백 0x20은 'Ġ'(U+0120)이 된다. vocab 파일에서 'Ġcapital'처럼 보이는 까닭
    assert table[0x20] == "Ġ"


def test_gpt2_numbers_from_post(gpt2_dir):
    tok = ByteBPE.from_folder(gpt2_dir, GPT2_PATTERN)
    # 글: GPT-2 vocab 50,257 = byte 256 + merge 50,000 + 특수 token 1
    assert len(tok.vocab) == 50_257 == 256 + 50_000 + 1
    assert len(tok.ranks) == 50_000
    # 글: 'The capital of France is' -> [464, 3139, 286, 4881, 318]
    assert tok.encode("The capital of France is") == [464, 3139, 286, 4881, 318]
    # 글: ' lowest'는 vocab에 통째로 있어 token 하나 [9016]
    assert tok.encode(" lowest") == [9016]
    # 글: '토크나이저'는 5글자, 15 byte, token 14개
    word = "토크나이저"
    assert (len(word), len(word.encode("utf-8")), len(tok.encode(word))) == (5, 15, 14)
    # 글: '토' 한 글자는 byte 3개가 각각 token -> [169, 228, 254]
    assert tok.encode("토") == [169, 228, 254]
    # 글: 'Tokenizers split sentences.'는 27글자, token 5개
    sentence = "Tokenizers split sentences."
    assert (len(sentence), len(tok.encode(sentence))) == (27, 5)


@pytest.mark.parametrize("text", SENTENCES)
def test_qwen3_matches_hf_tokenizer(qwen3_dir, text):
    from tokenizers import Tokenizer

    ours = ByteBPE.from_folder(qwen3_dir, QWEN_PATTERN, nfc=True)
    hf = Tokenizer.from_file(str(qwen3_dir / "tokenizer.json"))
    # 우리 encoder와 Hugging Face(Rust)가 같은 id를 내야 한다
    assert ours.encode(text) == hf.encode(text, add_special_tokens=False).ids
    # 되돌리면 원래 문장이다(byte 단위라 잃는 글자가 없다)
    assert ours.decode(ours.encode(text)) == text


def test_qwen3_vocab_rows(qwen3_dir):
    tok = ByteBPE.from_folder(qwen3_dir, QWEN_PATTERN, nfc=True)
    added = json.loads((qwen3_dir / "tokenizer.json").read_text())["added_tokens"]
    config = json.loads((qwen3_dir / "config.json").read_text())
    # 글(모델 폴더): BPE vocab 151,643개 + 특수 token 26개(id 151,643~151,668)
    assert len(tok.vocab) == 151_643
    assert [t["id"] for t in added] == list(range(151_643, 151_669))
    # 글: config의 vocab_size 151,936 - 151,669 = embedding 행 267개는 어떤 token도 쓰지 않는다
    assert config["vocab_size"] - (len(tok.vocab) + len(added)) == 267
    # 대화 끝 token <|im_end|>가 151,645이고 config의 eos_token_id다
    im_end = next(t["id"] for t in added if t["content"] == "<|im_end|>")
    assert im_end == config["eos_token_id"] == 151_645
