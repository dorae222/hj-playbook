"""eval case와 EvalSet: 질문, 불러야 할 tool, 기대하는 답을 적어 둔 것.

글 「ADK eval을 통과하면 에이전트가 제대로 답했다고 할 수 있을까?」의 EvalSet JSON을 그대로 읽는다.
eval case 하나는 턴(invocation)의 목록이다. 턴 하나에는 사용자의 말, 그 턴에 불러야 할 tool 호출
(순서대로), 기대하는 답이 들어 있다.

    {"eval_set_id": ..., "eval_cases": [{"eval_id": ..., "conversation": [
        {"user_content": {"parts": [{"text": ...}]},
         "intermediate_data": {"tool_uses": [{"name": ..., "args": {...}}]},
         "final_response": {"parts": [{"text": ...}]}}]}]}

실제: google-adk 1.34.1의 EvalSet, EvalCase, Invocation(pydantic 모델).
https://google.github.io/adk-docs/evaluate/
줄인 것: session_input, creation_timestamp, invocation_id 같은 칸은 읽지 않는다. parts는 text만 잇는다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mini_agent.trace import ToolUse

# 이 단계 폴더의 evalsets/. 글의 날씨 EvalSet이 있다.
EVALSET_DIR = Path(__file__).resolve().parents[1] / "evalsets"
WEATHER_EVALSET = EVALSET_DIR / "weather.evalset.json"


@dataclass(frozen=True)
class Invocation:
    """턴 하나의 기대값.

    Attributes:
        user: 사용자의 말.
        tool_uses: 이 턴에 불러야 할 tool 호출. 차례가 있다.
        final_response: 기대하는 답.
    """

    user: str
    tool_uses: tuple[ToolUse, ...]
    final_response: str


@dataclass(frozen=True)
class EvalCase:
    """채점할 대화 하나. 턴이 여럿일 수 있다."""

    eval_id: str
    conversation: tuple[Invocation, ...]


def _text(content: dict[str, Any] | None) -> str:
    """{"parts": [{"text": ...}, ...]}의 text를 잇는다. 없으면 빈 글자."""
    if not content:
        return ""
    return "".join(p.get("text", "") for p in content.get("parts", []))


def _invocation(raw: dict[str, Any]) -> Invocation:
    uses = (raw.get("intermediate_data") or {}).get("tool_uses", [])
    return Invocation(
        user=_text(raw.get("user_content")),
        tool_uses=tuple(ToolUse(u["name"], dict(u.get("args", {}))) for u in uses),
        final_response=_text(raw.get("final_response")),
    )


def load_evalset(path: Path = WEATHER_EVALSET) -> dict[str, EvalCase]:
    """EvalSet 파일을 읽어 eval_id → EvalCase로 돌려준다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        c["eval_id"]: EvalCase(c["eval_id"], tuple(_invocation(t) for t in c["conversation"]))
        for c in data["eval_cases"]
    }
