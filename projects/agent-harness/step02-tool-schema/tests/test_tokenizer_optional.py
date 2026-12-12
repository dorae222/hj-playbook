"""진짜 tokenizer가 있을 때만 도는 확인. 없으면 건너뛴다.

QWEN3_TOKENIZER 환경 변수에 Qwen3의 tokenizer.json과 tokenizer_config.json이 든 폴더를 주고,
transformers와 tokenizers를 함께 설치해 돌린다. DEPENDENCIES.md의 "token 표 다시 재기"를 본다.
1. render_qwen3가 transformers의 apply_chat_template과 글자까지 같은지.
2. data/tokens.json의 수가 tokenizer로 다시 센 값과 같은지.
"""

import json
import os
from pathlib import Path

import pytest

from mini_agent.hermes import render_qwen3
from mini_agent.labels import run_label
from mini_agent.tokens import QWEN3, TABLE_PATH, load_table, text_key
from mini_agent.weather import run_weather, weather_tool

TOKENIZER_DIR = os.environ.get("QWEN3_TOKENIZER", "")
transformers = pytest.importorskip("transformers") if TOKENIZER_DIR else None
pytestmark = pytest.mark.skipif(not TOKENIZER_DIR, reason="QWEN3_TOKENIZER가 없다")


@pytest.fixture(scope="module")
def tokenizer():
    return transformers.AutoTokenizer.from_pretrained(TOKENIZER_DIR)


def _cases():
    weather = run_weather().messages
    labels = run_label("bad_key", strict=True)[0].messages
    tools = [weather_tool().to_openai()]
    # 끝이 assistant 답인 목록(생각 블록 규칙), 중간까지만 자른 목록, tool 없는 목록을 섞는다.
    return [(weather[:k], tools) for k in range(1, len(weather) + 1)] + [(labels, [])]


def test_render_matches_apply_chat_template(tokenizer):
    # 손으로 옮긴 template이 원본 Jinja와 한 글자도 다르지 않아야 token 표의 수가 서버의 수와 같다.
    for messages, tools in _cases():
        expected = tokenizer.apply_chat_template(
            [m.to_openai() for m in messages],
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert render_qwen3(messages, tools) == expected


def test_table_matches_tokenizer(tokenizer):
    # 표의 수는 tokenizer로 다시 센 값과 같아야 한다. 표를 손으로 고치면 여기서 걸린다.
    table = load_table()[QWEN3]
    texts_path = Path(TABLE_PATH).with_name("token_texts.jsonl")
    rows = [
        json.loads(line) for line in texts_path.read_text(encoding="utf-8").splitlines() if line
    ]
    for row in (r for r in rows if r["encoding"] == QWEN3):
        assert table[text_key(row["text"])] == len(
            tokenizer.encode(row["text"], add_special_tokens=False)
        )
