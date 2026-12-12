"""AG-UI 이벤트: agent의 run 한 번을 화면으로 흘려보내는 JSON 객체들.

AG-UI(Agent User Interaction Protocol)는 agent와 사람이 보는 화면 사이에 오가는 소식의 모양을 정한다.
run 하나는 RUN_STARTED로 열려 RUN_FINISHED로 닫히고, 그 사이에 글(TEXT_MESSAGE_*), tool 호출
(TOOL_CALL_*), 상태(STATE_SNAPSHOT, STATE_DELTA)가 조각으로 온다. 이 모듈은 이벤트를 만들고,
SSE 한 덩어리의 바이트 수를 세고, 화면 쪽에서 이벤트를 차례로 적용하는 일을 한다.

실제:
- AG-UI Specification 1.0, Event Streams: https://docs.ag-ui.com/spec/1.0/events/index
- Tool Calls(TOOL_CALL_END 전에는 인자대로 움직이지 않는다):
  https://docs.ag-ui.com/spec/1.0/events/tool-calls
- Snapshots and Deltas(patch는 원자적으로 적용한다):
  https://docs.ag-ui.com/spec/1.0/basic/patterns/snapshots
- HTTP + SSE 전송(data: 줄 하나에 이벤트 하나): https://docs.ag-ui.com/spec/1.0/basic/transports/http-sse
- JSON Patch, RFC 6902: https://datatracker.ietf.org/doc/html/rfc6902

줄인 것: 31가지 이벤트 가운데 예제가 쓰는 10가지만 만든다. JSON Patch는 add, replace, remove만 다룬다
(test, move, copy는 없다). 스키마 검사는 하지 않는다. 공식 Python SDK는 ag-ui-protocol이다.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

Event = dict[str, Any]

# 스펙 1.0이 정한 이벤트 종류의 수. 예제는 그 가운데 10가지를 쓴다.
SPEC_EVENT_TYPES = 31


def run_started(thread_id: str, run_id: str) -> Event:
    """run의 시작. 스펙이 producer에게 꼭 보내라고 하는 둘 가운데 하나다."""
    return {"type": "RUN_STARTED", "threadId": thread_id, "runId": run_id}


def run_finished(thread_id: str, run_id: str, outcome: dict[str, Any] | None = None) -> Event:
    """run의 끝. outcome이 interrupt면 run이 바깥의 답을 기다리며 끝났다는 뜻이다."""
    event: Event = {"type": "RUN_FINISHED", "threadId": thread_id, "runId": run_id}
    if outcome is not None:
        event["outcome"] = outcome
    return event


def text_message(message_id: str, chunks: Sequence[str]) -> list[Event]:
    """글 한 줄: START, 조각마다 CONTENT, END. 조각마다 messageId가 붙어 말풍선을 가린다."""
    events: list[Event] = [
        {"type": "TEXT_MESSAGE_START", "messageId": message_id, "role": "assistant"}
    ]
    for chunk in chunks:
        events.append({"type": "TEXT_MESSAGE_CONTENT", "messageId": message_id, "delta": chunk})
    events.append({"type": "TEXT_MESSAGE_END", "messageId": message_id})
    return events


def tool_call(call_id: str, name: str, arg_chunks: Sequence[str], parent: str) -> list[Event]:
    """tool 호출 하나: START, 인자 조각마다 ARGS, END. 인자는 JSON 글자를 잘라 보낸 것이다."""
    start = {"type": "TOOL_CALL_START", "toolCallId": call_id, "toolCallName": name}
    # parentMessageId: 이 호출을 낸 말풍선. 화면이 카드를 말풍선 아래에 붙일 때 쓴다.
    events: list[Event] = [{**start, "parentMessageId": parent}]
    for chunk in arg_chunks:
        events.append({"type": "TOOL_CALL_ARGS", "toolCallId": call_id, "delta": chunk})
    events.append({"type": "TOOL_CALL_END", "toolCallId": call_id})
    return events


def state_snapshot(state: dict[str, Any]) -> Event:
    """상태 전체. 화면의 값을 통째로 바꾼다."""
    return {"type": "STATE_SNAPSHOT", "snapshot": state}


def state_delta(ops: list[dict[str, Any]]) -> Event:
    """바뀐 곳만. RFC 6902 JSON Patch 연산 목록이다."""
    return {"type": "STATE_DELTA", "delta": ops}


def sse_bytes(event: Event) -> int:
    """SSE 한 덩어리 'data: {...}\\n\\n'의 UTF-8 바이트 수.

    JSON은 공백 없이(separators=(",", ":")), 한글은 그대로(ensure_ascii=False) 적는다.
    글의 바이트 표(127/103, 24103/106 등)가 이 방식으로 잰 값이다.
    """
    body = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    return len(("data: " + body + "\n\n").encode("utf-8"))


class PatchError(ValueError):
    """patch의 연산 하나가 적용되지 않을 때. 경로가 없거나 위치가 틀린 경우다."""


def apply_patch(doc: dict[str, Any], ops: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """JSON Patch를 원자적으로 적용한 새 문서를 돌려준다. doc은 바꾸지 않는다.

    연산 하나라도 실패하면 PatchError를 던지고, 앞 연산이 바꾼 것도 남지 않는다(복사본에만 적용하므로).
    스펙: "MUST NOT keep a partially applied result".
    """
    out = copy.deepcopy(doc)
    for op in ops:
        _apply_one(out, op)
    return out


def _apply_one(doc: dict[str, Any], op: dict[str, Any]) -> None:
    *parents, last = op["path"].lstrip("/").split("/")
    target: Any = doc
    for key in parents:
        try:
            target = target[int(key)] if isinstance(target, list) else target[key]
        except (KeyError, IndexError, ValueError) as e:
            raise PatchError(f"{op['op']} {op['path']}: 경로 '{key}'가 없다") from e
    if isinstance(target, list):
        _apply_list(target, op, last)
    elif op["op"] == "add" or (op["op"] in ("replace", "remove") and last in target):
        if op["op"] == "remove":
            del target[last]
        else:
            target[last] = op["value"]
    else:
        raise PatchError(f"{op['op']} {op['path']}: '{last}'가 없다")


def _apply_list(target: list[Any], op: dict[str, Any], last: str) -> None:
    # 목록의 "-"는 끝에 더하라는 뜻이다(RFC 6902 4.1).
    index = len(target) if last == "-" else int(last)
    if op["op"] == "add" and 0 <= index <= len(target):
        target.insert(index, op["value"])
    elif op["op"] in ("replace", "remove") and 0 <= index < len(target):
        if op["op"] == "remove":
            del target[index]
        else:
            target[index] = op["value"]
    else:
        raise PatchError(f"{op['op']} /{last}: 목록 길이 {len(target)}에 맞지 않는 위치")


@dataclass
class Screen:
    """화면 쪽(consumer). 이벤트를 도착한 순서대로 적용해 말풍선, tool 카드, 상태를 고친다.

    Attributes:
        texts: messageId별 말풍선 글자.
        cards: toolCallId별 tool 카드. name, args(이어 붙인 글자), closed.
        state: 화면이 가진 상태. agent의 상태와 같다고 믿고 delta를 적용한다.
        run: 지금 run의 처지. "실행 중" 또는 끝난 방식(success, interrupt).
        warnings: 적용하지 못한 patch 같은 경고.
    """

    texts: dict[str, str] = field(default_factory=dict)
    cards: dict[str, dict[str, Any]] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    run: str = ""
    warnings: list[str] = field(default_factory=list)

    def apply(self, event: Event) -> str:
        """이벤트 하나를 적용하고, 화면에 생긴 일을 한 줄로 돌려준다."""
        kind = event["type"].split("_")[0]
        handler = {"RUN": self._run, "TEXT": self._text, "TOOL": self._tool, "STATE": self._state}
        return handler[kind](event)

    def _run(self, event: Event) -> str:
        if event["type"] == "RUN_STARTED":
            self.run = "실행 중"
            return "실행 중 표시"
        outcome = event.get("outcome", {"type": "success"})
        self.run = outcome["type"]
        if outcome["type"] == "interrupt":
            ask = outcome["interrupts"][0]["message"]
            return f"run 끝, outcome = interrupt, 물음 = {ask!r}"
        return f"run 끝, outcome = {outcome['type']}"

    def _text(self, event: Event) -> str:
        mid = event["messageId"]
        if event["type"] == "TEXT_MESSAGE_START":
            self.texts[mid] = ""
            return "빈 말풍선"
        if event["type"] == "TEXT_MESSAGE_END":
            return "말풍선 닫힘"
        self.texts[mid] += event["delta"]
        return f"말풍선 = {self.texts[mid]!r}"

    def _tool(self, event: Event) -> str:
        cid = event["toolCallId"]
        if event["type"] == "TOOL_CALL_START":
            self.cards[cid] = {"name": event["toolCallName"], "args": "", "closed": False}
            return f"카드 '{event['toolCallName']}' 열림"
        card = self.cards[cid]
        if event["type"] == "TOOL_CALL_END":
            # 닫힌 뒤에야 인자를 확정한다. 그 전에는 JSON으로 읽혀도 앞부분일 수 있다.
            card["closed"] = True
            return f"인자 확정: to = {json.loads(card['args'])['to']}"
        card["args"] += event["delta"]
        readable = "JSON으로 읽힘" if is_json(card["args"]) else "아직 JSON이 아님"
        return f"인자 {len(card['args'])}자, {readable}"

    def _state(self, event: Event) -> str:
        if event["type"] == "STATE_SNAPSHOT":
            self.state = copy.deepcopy(event["snapshot"])
        else:
            try:
                self.state = apply_patch(self.state, event["delta"])
            except PatchError as e:
                # 통째로 버리고 이전 값을 지킨 채 경고를 남긴다.
                self.warnings.append(str(e))
                return f"patch 버림({e}), 상태 그대로"
        return f"상태 = {json.dumps(self.state, ensure_ascii=False)}"


def is_json(text: str) -> bool:
    """글자가 JSON 하나로 읽히는지. 조각을 이어 붙이는 중에는 대개 읽히지 않는다."""
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return False
    return True


def family(event: Event) -> str:
    """이벤트의 묶음 이름: run, 글, tool 호출, 상태."""
    names = {"RUN": "run", "TEXT": "글", "TOOL": "tool 호출", "STATE": "상태"}
    return names[event["type"].split("_")[0]]
