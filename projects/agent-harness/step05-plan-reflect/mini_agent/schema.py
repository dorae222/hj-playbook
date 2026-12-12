"""tool 인자를 JSON Schema로 검사한다. 모델이 낸 인자는 실행 전에 이 문을 지난다.

모델은 인자를 글자로 낸다. 이름을 잘못 쓰거나, 없는 키를 넣거나, 후보에 없는 값을 넣을 수 있다.
검사 없이 함수에 넘기면 함수 안에서 TypeError나 ValueError가 나고, 그 예외가 무엇을 뜻하는지
모델이 알기 어렵다. 실행 전에 schema로 검사하면 "무엇이 틀렸는지"를 한 줄로 돌려줄 수 있다.

검사하는 것(JSON Schema draft 2020-12의 일부):
- type: object, string, integer, number, boolean, array
- required: 빠진 키
- properties + additionalProperties: false: 모르는 키
- enum: 후보 밖 값
- items: 배열 원소의 schema

실제: OpenAI의 strict function calling은 같은 schema를 생성 단계에서 강제한다(Structured Outputs).
https://platform.openai.com/docs/guides/function-calling
DSPy 3.3.0의 ReAct는 인자를 dict[str, Any]로만 받아 키를 검사하지 않는다.
https://github.com/stanfordnlp/dspy/blob/3.3.0/dspy/predict/react.py
줄인 것: $ref, oneOf/anyOf, pattern, minimum/maximum, format은 보지 않는다.
"""

from __future__ import annotations

from typing import Any

# JSON Schema의 type 이름 → Python 타입. bool은 int의 하위 타입이라 따로 막는다.
_TYPES: dict[str, type | tuple[type, ...]] = {
    "object": dict,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
}


def validate(schema: dict[str, Any], value: Any, path: str = "") -> list[str]:
    """value가 schema에 맞지 않는 곳을 모두 찾아 한 줄씩 돌려준다. 맞으면 빈 목록.

    Example:
        >>> s = {"type": "object", "properties": {"city": {"type": "string", "enum": ["Seoul"]}},
        ...      "required": ["city"], "additionalProperties": False}
        >>> validate(s, {"city": "Busan", "x": 1})
        ["unexpected argument 'x'", "city: 'Busan' is not one of ['Seoul']"]
    """
    errors = _check_type(schema, value, path)
    if errors:
        return errors
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path or 'value'}: {value!r} is not one of {schema['enum']}")
    if schema.get("type") == "object":
        errors += _check_object(schema, value, path)
    if schema.get("type") == "array" and "items" in schema:
        for i, item in enumerate(value):
            errors += validate(schema["items"], item, f"{path}[{i}]")
    return errors


def _check_type(schema: dict[str, Any], value: Any, path: str) -> list[str]:
    expected = schema.get("type")
    if expected is None:
        return []
    ok = isinstance(value, _TYPES[expected])
    # True도 int로 통과하므로, integer와 number에서는 bool을 따로 막는다.
    if expected in ("integer", "number") and isinstance(value, bool):
        ok = False
    if ok:
        return []
    return [f"{path or 'value'}: expected {expected}, got {type(value).__name__}"]


def _check_object(schema: dict[str, Any], value: dict[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    props: dict[str, Any] = schema.get("properties", {})
    prefix = f"{path}." if path else ""
    if schema.get("additionalProperties") is False:
        errors += [f"unexpected argument {prefix + k!r}" for k in value if k not in props]
    errors += [
        f"missing required argument {prefix + k!r}"
        for k in schema.get("required", [])
        if k not in value
    ]
    for key, sub in props.items():
        if key in value:
            errors += validate(sub, value[key], f"{prefix}{key}")
    return errors
