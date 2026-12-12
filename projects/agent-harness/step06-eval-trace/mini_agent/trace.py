"""agent 실행 한 번을 trace event의 줄로 남기고, 그 줄에서 tool 호출 목록을 다시 꺼낸다.

RunResult는 메모리 안의 객체라 프로그램이 끝나면 사라진다. 평가는 실행이 끝난 뒤, 다른 프로그램에서,
다른 날 한다. 그래서 실행 중에 생긴 일을 한 줄에 하나씩 JSON Lines 파일로 적어 둔다.
평가 쪽은 이 파일만 읽어 "어떤 tool을 어떤 인자로 불렀나"와 "무엇을 답했나"를 다시 만든다.

event는 세 가지다.
- chat: 모델 호출 한 번. 입력·생성 token 수와, 모델이 부르겠다고 한 tool 이름을 담는다.
- execute_tool: tool 실행 한 번. 이름, 인자, 결과, 실패 여부를 담는다.
- invoke_agent: 실행 전체. 마지막 답과 멈춘 까닭, 호출 수를 담는다. 맨 끝에 한 줄 둔다.

실제: 이름과 속성 키는 OpenTelemetry의 생성형 AI semantic conventions(아직 Development 단계)를 따랐다.
https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/
ADK eval도 실행 중의 event에서 function call을 골라 실제 tool 호출 목록을 만든다.
https://google.github.io/adk-docs/evaluate/
줄인 것: span의 시작·끝 시각, trace id와 부모 span id, 내보내기(exporter)는 없다.
한 줄이 span 하나이고, 줄의 차례가 일어난 차례다.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mini_agent.loop import RunResult

CHAT = "chat"
EXECUTE_TOOL = "execute_tool"
INVOKE_AGENT = "invoke_agent"
# semantic conventions의 속성 키. 실제 이름을 그대로 써야 다른 도구가 읽을 수 있다.
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_ARGS = "gen_ai.tool.call.arguments"
TOOL_RESULT = "gen_ai.tool.call.result"


@dataclass(frozen=True)
class TraceEvent:
    """trace의 한 줄.

    Attributes:
        run_id: 어느 실행의 event인지. 파일 하나에 여러 실행을 이어 적을 때 가른다.
        operation: chat, execute_tool, invoke_agent 가운데 하나(gen_ai.operation.name).
        turn: 몇 번째 모델 호출에서 생긴 일인지. invoke_agent는 마지막 호출 번호.
        attrs: 속성. 키는 위의 상수를 쓴다.
    """

    run_id: str
    operation: str
    turn: int
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolUse:
    """평가가 보는 tool 호출 하나. 이름과 인자만 본다(호출 id와 결과는 보지 않는다)."""

    name: str
    args: dict[str, Any]

    def short(self) -> str:
        """get_weather(city=Seoul) 꼴."""
        inner = ", ".join(f"{k}={v}" for k, v in self.args.items())
        return f"{self.name}({inner})"


def trace_run(run: RunResult, run_id: str) -> list[TraceEvent]:
    """RunResult 하나를 event 줄로 바꾼다. 차례: 호출마다 chat, 그 호출이 부른 tool마다 execute_tool."""
    events: list[TraceEvent] = []
    for call in run.calls:
        names = [c.name for c in call.reply.tool_calls]
        usage = {INPUT_TOKENS: call.prompt_tokens, OUTPUT_TOKENS: call.completion_tokens}
        events.append(TraceEvent(run_id, CHAT, call.turn, {**usage, "tool_calls": names}))
        for tr in (r for r in run.tool_runs if r.turn == call.turn):
            attrs = {
                TOOL_NAME: tr.call.name,
                TOOL_CALL_ID: tr.call.id,
                TOOL_ARGS: dict(tr.call.arguments),
                TOOL_RESULT: tr.result.content,
                "is_error": tr.result.is_error,
            }
            events.append(TraceEvent(run_id, EXECUTE_TOOL, call.turn, attrs))
    last = run.calls[-1].turn if run.calls else 0
    final = {"answer": run.answer, "stopped": run.stopped, "llm_calls": len(run.calls)}
    events.append(TraceEvent(run_id, INVOKE_AGENT, last, final))
    return events


def write_jsonl(events: Iterable[TraceEvent], path: Path) -> int:
    """event를 한 줄에 하나씩 파일 끝에 붙인다. 붙인 줄 수를 돌려준다."""
    lines = [json.dumps(asdict(e), ensure_ascii=False) for e in events]
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(line + "\n" for line in lines)
    return len(lines)


def read_jsonl(path: Path) -> list[TraceEvent]:
    """write_jsonl로 적은 파일을 읽는다. 빈 줄은 건너뛴다."""
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return [TraceEvent(**row) for row in rows]


def runs_of(events: Sequence[TraceEvent]) -> dict[str, list[TraceEvent]]:
    """run_id별로 event를 모은다. 파일에 적힌 차례를 지킨다."""
    out: dict[str, list[TraceEvent]] = {}
    for e in events:
        out.setdefault(e.run_id, []).append(e)
    return out


def tool_uses(events: Sequence[TraceEvent]) -> list[ToolUse]:
    """실행 하나의 event에서 실제 tool 호출 목록을 꺼낸다. 실패한 호출도 넣는다(부른 것은 부른 것이다)."""
    return [
        ToolUse(e.attrs[TOOL_NAME], dict(e.attrs[TOOL_ARGS]))
        for e in events
        if e.operation == EXECUTE_TOOL
    ]


def final_answer(events: Sequence[TraceEvent]) -> str:
    """실행 하나의 마지막 답. 답 없이 멈췄으면 빈 글자."""
    ends = [e for e in events if e.operation == INVOKE_AGENT]
    return (ends[-1].attrs.get("answer") or "") if ends else ""


def usage(events: Sequence[TraceEvent]) -> tuple[int, int]:
    """실행 하나의 (입력 token 합, 생성 token 합)."""
    chats = [e for e in events if e.operation == CHAT]
    return sum(e.attrs[INPUT_TOKENS] for e in chats), sum(e.attrs[OUTPUT_TOKENS] for e in chats)
