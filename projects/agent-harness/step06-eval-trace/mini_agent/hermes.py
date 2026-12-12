"""Qwen3가 읽고 쓰는 글자: chat template으로 prompt를 만들고, hermes 규칙으로 tool 호출을 읽는다.

모델은 JSON 필드를 받지도 내지도 않는다. 앞에서는 chat template이 messages와 tools를 prompt 글자
하나로 바꾸고, 뒤에서는 서빙 엔진의 parser가 생성된 글자에서 `<tool_call>` 블록을 찾아 tool_calls로
되돌린다. 이 파일은 그 두 번역을 Python으로 다시 쓴다.

실제:
- Qwen3의 chat template(Hugging Face Qwen/Qwen3-0.6B, Qwen/Qwen3-8B의 tokenizer_config.json).
  https://huggingface.co/Qwen/Qwen3-0.6B
- vLLM v0.34.0의 hermes parser. Qwen3의 JSON tool call도 이 parser로 읽는다.
  https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/tool_parsers/hermes_tool_parser.py
  https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/tool_calling.md
줄인 것: 이미지 content, reasoning_content 필드, 스트리밍 parser는 없다. 생성 중간에 끊긴 글자를
조금씩 읽는 쪽(extract_tool_calls_streaming)은 다루지 않는다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mini_agent.messages import Message, ToolCall

# template이 tool 목록 앞뒤에 붙이는 영어 안내문. Qwen3 chat template의 글자 그대로다.
TOOLS_HEADER = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
TOOLS_FOOTER = (
    "\n</tools>\n\nFor each function call, return a json object with function name and "
    "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
)
# thinking을 끈 설정에서 generation prompt 뒤에 붙는 빈 생각 블록.
EMPTY_THINK = "<think>\n\n</think>\n\n"
# 생성을 멈추는 token. 서버는 이 token을 응답 글자에서 뺀다.
IM_END = "<|im_end|>"

# vLLM hermes_tool_parser.py 38행의 정규식. 닫는 태그가 없으면 글자 끝까지 잡는다.
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL)


def tojson(value: Any) -> str:
    """template의 tojson 필터와 같은 꼴. 한글은 그대로 두고, 구분자는 ', '와 ': '다.

    실제: transformers의 chat template은 json.dumps(ensure_ascii=False)로 tojson을 바꿔 둔다.
    """
    return json.dumps(value, ensure_ascii=False)


def render_tool_call(call: ToolCall) -> str:
    """tool 호출 하나를 Qwen3가 쓰는 `<tool_call>` 블록 글자로."""
    return f'<tool_call>\n{{"name": "{call.name}", "arguments": {tojson(call.arguments)}}}\n</tool_call>'


def render_completion(content: str, calls: Sequence[ToolCall]) -> str:
    """assistant 메시지 하나를 모델이 생성했을 글자로. 멈춤 token은 붙이지 않는다."""
    parts = [content] if content else []
    parts += [render_tool_call(c) for c in calls]
    return "\n".join(parts)


def render_qwen3(
    messages: Sequence[Message],
    tools: Sequence[dict[str, Any]] = (),
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """messages와 tools를 Qwen3 chat template과 같은 prompt 글자로 바꾼다.

    Args:
        messages: 메시지 목록.
        tools: OpenAI 꼴 tool 정의 dict 목록(Tool.to_openai()의 결과).
        add_generation_prompt: 끝에 assistant 차례를 열어 둘지.
        enable_thinking: False면 빈 생각 블록을 붙여 생각을 건너뛰게 한다.

    Example:
        >>> render_qwen3([Message("user", "안녕")])
        '<|im_start|>user\\n안녕<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'
    """
    out = [_header(messages, tools)]
    last_query = _last_query_index(messages)
    for i in range(len(messages)):
        out.append(_render_one(messages, i, last_query))
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n" + ("" if enable_thinking else EMPTY_THINK))
    return "".join(out)


def _header(messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> str:
    first_system = messages[0].content if messages and messages[0].role == "system" else None
    if not tools:
        return "" if first_system is None else f"<|im_start|>system\n{first_system}<|im_end|>\n"
    head = "<|im_start|>system\n" + ("" if first_system is None else first_system + "\n\n")
    return head + TOOLS_HEADER + "".join("\n" + tojson(t) for t in tools) + TOOLS_FOOTER


def _is_tool_response(text: str) -> bool:
    return text.startswith("<tool_response>") and text.endswith("</tool_response>")


def _last_query_index(messages: Sequence[Message]) -> int:
    """뒤에서부터 보아 사람이 쓴 마지막 user 메시지의 자리. 그 뒤의 assistant만 생각 블록을 붙인다."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "user" and not _is_tool_response(messages[i].content):
            return i
    return len(messages) - 1


def _render_one(messages: Sequence[Message], i: int, last_query: int) -> str:
    m = messages[i]
    if m.role == "user" or (m.role == "system" and i > 0):
        return f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n"
    if m.role == "assistant":
        return _render_assistant(m, after_query=i > last_query, is_last=i == len(messages) - 1)
    if m.role == "tool":
        # 이어진 tool 결과는 user 차례 하나에 묶는다. 앞이 tool이 아니면 차례를 열고, 뒤가 tool이 아니면 닫는다.
        opens = i == 0 or messages[i - 1].role != "tool"
        closes = i == len(messages) - 1 or messages[i + 1].role != "tool"
        body = f"\n<tool_response>\n{m.content}\n</tool_response>"
        return ("<|im_start|>user" if opens else "") + body + ("<|im_end|>\n" if closes else "")
    return ""  # 맨 앞 system은 _header가 이미 썼다.


def _render_assistant(m: Message, after_query: bool, is_last: bool) -> str:
    content, reasoning = m.content, ""
    if "</think>" in content:
        reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
        content = content.split("</think>")[-1].lstrip("\n")
    if after_query and (is_last or reasoning):
        # template은 줄바꿈만 깎는다(strip('\n')). 공백은 그대로 둔다.
        think = reasoning.strip("\n")
        text = "<|im_start|>assistant\n<think>\n" + think + "\n</think>\n\n" + content.lstrip("\n")
    else:
        text = f"<|im_start|>assistant\n{content}"
    for k, call in enumerate(m.tool_calls):
        if k > 0 or content:
            text += "\n"
        text += render_tool_call(call)
    return text + "<|im_end|>\n"


@dataclass(frozen=True)
class Parsed:
    """parser가 생성 글자에서 읽어 낸 것. 서버 응답의 content와 tool_calls 자리다.

    Attributes:
        content: tool 호출 앞의 글자. 비면 None(vLLM이 그렇게 돌려준다).
        tool_calls: 읽어 낸 호출. arguments는 dict로 둔다. 서버 응답에서는 JSON 글자다.
    """

    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()


def parse_hermes(text: str, first_id: int = 1) -> Parsed:
    """생성 글자에서 `<tool_call>` 블록을 찾아 tool 호출로 읽는다.

    블록이 없으면 글자 전체가 content다. 블록 안의 JSON이 깨졌으면 호출을 하나도 만들지 않고 글자
    전체를 content로 돌려준다. 실제: vLLM Hermes2ProToolParser.extract_tool_calls의 except 분기.
    """
    if "<tool_call>" not in text:
        return Parsed(text)
    try:
        raw = [json.loads(a if a else b) for a, b in TOOL_CALL_RE.findall(text)]
        calls = tuple(
            ToolCall(f"call_{first_id + k}", r["name"], dict(r.get("arguments", {})))
            for k, r in enumerate(raw)
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return Parsed(text)
    content = text[: text.find("<tool_call>")]
    return Parsed(content or None, calls)


def parse_none(text: str, first_id: int = 1) -> Parsed:
    """parser를 켜지 않은 서버. 생성 글자를 모두 content로 돌려준다."""
    return Parsed(text)


def to_message(parsed: Parsed) -> Message:
    """parser 결과를 assistant 메시지로. content가 None이면 빈 글자로 둔다."""
    return Message("assistant", parsed.content or "", tool_calls=parsed.tool_calls)
