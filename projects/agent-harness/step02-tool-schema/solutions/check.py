"""step02 과제의 답을 코드로 확인한다. 단계 폴더에서 `python -m solutions.check`로 돌린다."""

from __future__ import annotations

import json
from typing import Any

from mini_agent.hermes import TOOL_CALL_RE, Parsed, parse_hermes, render_qwen3
from mini_agent.labels import Calls, glossary_tool, run_label, start_messages
from mini_agent.messages import ToolCall
from mini_agent.schema import validate

# 과제 1: 측정한 값(Qwen3 tokenizer, data/tokens.json)
STRICT_PROMPTS = [292, 376, 433]
LOOSE_PROMPTS = [243, 302, 359]


def exercise1() -> None:
    """strict schema는 호출마다 enum과 required만큼 prompt를 늘린다."""
    strict = run_label("bad_value", strict=True)[0].prompt_tokens
    loose = run_label("bad_value", strict=False)[0].prompt_tokens
    print(f"과제 1: strict {strict} 합 {sum(strict)} / loose {loose} 합 {sum(loose)}")
    assert strict == STRICT_PROMPTS and loose == LOOSE_PROMPTS
    assert strict[0] - loose[0] == 49 and sum(strict) - sum(loose) == 197
    a = render_qwen3(start_messages(), [glossary_tool(True, Calls()).to_openai()])
    b = render_qwen3(start_messages(), [glossary_tool(False, Calls()).to_openai()])
    # 두 prompt는 parameters 부분만 다르다.
    diff_strict = a.split('"parameters": ')[1].split("}}\n</tools>")[0]
    diff_loose = b.split('"parameters": ')[1].split("}}\n</tools>")[0]
    print(f"  strict parameters: {diff_strict}")
    print(f"  loose  parameters: {diff_loose}")
    assert a.replace(diff_strict, "") == b.replace(diff_loose, "")


def validate_range(schema: dict[str, Any], value: Any, path: str = "") -> list[str]:
    """validate에 minimum과 maximum 검사를 더한다. 타입이 틀렸으면 범위는 보지 않는다."""
    errors = validate(schema, value, path)
    if errors:
        return errors
    if schema.get("type") == "object":
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                errors += validate_range(sub, value[key], f"{path}.{key}" if path else key)
        return errors
    name = path or "value"
    if "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{name}: {value} is less than minimum {schema['minimum']}")
    if "maximum" in schema and value > schema["maximum"]:
        errors.append(f"{name}: {value} is greater than maximum {schema['maximum']}")
    return errors


def exercise2() -> None:
    """주문 번호 0은 걸리고 1042는 지난다."""
    schema = {
        "type": "object",
        "properties": {"order_id": {"type": "integer", "minimum": 1}},
        "required": ["order_id"],
    }
    bad, good = validate_range(schema, {"order_id": 0}), validate_range(schema, {"order_id": 1042})
    print(f"과제 2: order_id=0 -> {bad}, order_id=1042 -> {good}")
    assert bad == ["order_id: 0 is less than minimum 1"] and good == []


HALF_BROKEN = (
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Seoul"}}\n</tool_call>\n'
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}\n</tool_call>'
)


def parse_each(text: str) -> Parsed:
    """블록마다 따로 읽어 성한 블록만 호출로 돌려준다."""
    calls = []
    for a, b in TOOL_CALL_RE.findall(text):
        try:
            raw = json.loads(a if a else b)
        except json.JSONDecodeError:
            continue
        calls.append(ToolCall(f"call_{len(calls) + 1}", raw["name"], raw.get("arguments", {})))
    content = text[: text.find("<tool_call>")] if "<tool_call>" in text else text
    return Parsed(content or None, tuple(calls))


def exercise3() -> None:
    """hermes는 하나라도 깨지면 모두 버리고, parse_each는 성한 것만 남긴다."""
    whole = parse_hermes(HALF_BROKEN)
    each = parse_each(HALF_BROKEN)
    print(f"과제 3: hermes 호출 {len(whole.tool_calls)}개, content {len(whole.content or '')}자")
    print(f"  parse_each 호출 {[c.arguments for c in each.tool_calls]}")
    assert whole.tool_calls == () and whole.content == HALF_BROKEN
    assert [c.arguments for c in each.tool_calls] == [{"city": "Seoul"}]


if __name__ == "__main__":
    exercise1()
    exercise2()
    exercise3()
    print("모두 맞다.")
