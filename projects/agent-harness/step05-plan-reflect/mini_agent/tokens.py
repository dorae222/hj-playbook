"""모델에 들어가는 입력 token 수를 세는 쪽.

agent의 비용은 대부분 입력 token이다. 호출마다 메시지 목록 전체와 tool 정의를 다시 보내므로,
목록이 길어질수록 같은 앞부분을 몇 번이고 다시 읽는다. 이 파일은 "메시지 목록 → token 수"를 정한다.

두 가지 counter가 있다.
- AssumedCost: 글 「Workflow와 Agent는 무엇이 다를까?」가 정한 가정 값. step01의 주문 예제가 쓴다.
- TokenTable: 진짜 tokenizer로 미리 잰 값의 표(data/tokens.json). step02부터 쓴다.

TokenTable은 tokenizer를 들고 다니지 않는다. 글자의 sha256 앞 16자리를 열쇠로 token 수를 찾는다.
그래서 테스트는 tokenizer 없이 돌고, 늘 같은 수가 나온다. 표에 없는 글자를 만나면 멈춘다.
글자를 바꿨다면 기록 모드로 테스트를 돌려 새 글자를 모으고 tools/measure_tokens.py로 다시 잰다.

실제: 서버는 응답의 usage.prompt_tokens로 이 수를 알려 준다. vLLM은 chat template으로 만든
prompt 글자를 tokenizer에 넣어 센다. 여기서는 render_qwen3가 그 prompt 글자를 만든다.
줄인 것: 이미지 token, 서버가 prefix cache로 아낀 token은 세지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mini_agent.hermes import render_qwen3
from mini_agent.messages import Message

# 표 파일. 단계 폴더 두 칸 위의 data/에 있고, 여섯 단계가 같이 쓴다.
TABLE_PATH = Path(__file__).resolve().parents[2] / "data" / "tokens.json"
# 이 환경 변수에 파일 경로를 주면, 표에 없는 글자를 그 파일에 모으고 0을 돌려준다(기록 모드).
RECORD_ENV = "AH_RECORD_TOKENS"
QWEN3 = "qwen3"
O200K = "o200k_base"


class TokenCounter(Protocol):
    """메시지 목록 하나를 모델에 넣을 때의 입력 token 수를 센다."""

    def count(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()) -> int:
        """messages와 tools를 한 번에 넣을 때의 입력 token 수."""
        ...


@dataclass(frozen=True)
class AssumedCost:
    """메시지 종류마다 정해 둔 token 수를 더하는 counter.

    Attributes:
        system: system 글자 → token 수. tool 설명의 몫도 이 값 안에 넣었다.
        user: user 메시지 하나.
        tool_call: tool을 부르는 assistant 메시지 하나.
        tool_result: tool 이름 → 성공한 결과 하나의 token 수.
        error_result: 실패한 결과 하나.
    """

    system: Mapping[str, int]
    user: int
    tool_call: int
    tool_result: Mapping[str, int] = field(default_factory=dict)
    error_result: int = 0

    def count(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()) -> int:
        """메시지마다 가정 값을 찾아 더한다. tools는 system 값에 이미 들어 있어 보지 않는다."""
        return sum(self._one(m) for m in messages)

    def _one(self, m: Message) -> int:
        if m.role == "system":
            return self.system[m.content]
        if m.role == "user":
            return self.user
        if m.role == "assistant":
            # 이 예제에서 목록에 남는 assistant 메시지는 tool 호출뿐이다.
            return self.tool_call
        if m.is_error:
            return self.error_result
        return self.tool_result[m.name or ""]


class MissingTokenCount(KeyError):
    """표에 없는 글자를 셌을 때. 메시지에 다시 재는 방법을 적는다."""


def text_key(text: str) -> str:
    """표의 열쇠. 글자를 UTF-8로 바꾼 sha256의 앞 16자리(64비트)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class TokenTable:
    """미리 잰 token 수의 표로 세는 counter.

    Attributes:
        encoding: 표의 구역 이름. "qwen3"(Qwen3 tokenizer) 또는 "o200k_base"(tiktoken).
        table: 열쇠 → token 수. 비워 두면 TABLE_PATH에서 읽는다.
    """

    encoding: str = QWEN3
    table: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.table:
            self.table = load_table().get(self.encoding, {})

    def count_text(self, text: str) -> int:
        """글자 하나의 token 수. special token(<|im_start|> 등)은 token 하나로 센다."""
        key = text_key(text)
        if key in self.table:
            return self.table[key]
        if os.environ.get(RECORD_ENV):
            _record(text, self.encoding)
            return 0
        raise MissingTokenCount(
            f"token 표에 없는 글자다({self.encoding}, {key}). {RECORD_ENV}=<파일>로 pytest를 돌려 모은 뒤 "
            f"tools/measure_tokens.py로 다시 잰다. 글자 앞부분: {text[:60]!r}"
        )

    def count(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()) -> int:
        """Qwen3 chat template으로 만든 prompt 글자의 token 수. generation prompt까지 센다."""
        return self.count_text(render_qwen3(messages, tools))


def load_table(path: Path = TABLE_PATH) -> dict[str, dict[str, int]]:
    """표 파일을 읽는다. {"qwen3": {열쇠: 수}, "o200k_base": {...}, "_meta": {...}} 꼴이다."""
    if not path.exists():
        # 처음 표를 만들 때(기록 모드)만 여기로 온다. 빈 표면 모든 글자가 "표에 없는 글자"가 된다.
        return {QWEN3: {}, O200K: {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _record(text: str, encoding: str) -> None:
    """기록 모드: 표에 없는 글자를 JSON Lines 파일 끝에 붙인다."""
    with open(os.environ[RECORD_ENV], "a", encoding="utf-8") as f:
        f.write(json.dumps({"encoding": encoding, "text": text}, ensure_ascii=False) + "\n")
