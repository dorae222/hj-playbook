"""JSON Schema 검사기(schema.validate)의 규칙."""

from mini_agent.labels import LABEL_SCHEMA
from mini_agent.schema import validate
from mini_agent.weather import WEATHER_SCHEMA


def test_valid_arguments_have_no_errors():
    # 맞는 인자는 빈 목록. unit은 required가 아니라 빠져도 된다.
    assert validate(WEATHER_SCHEMA, {"city": "Seoul"}) == []
    assert validate(WEATHER_SCHEMA, {"city": "Tokyo", "unit": "fahrenheit"}) == []


def test_enum_rejects_value_outside_candidates():
    # 글의 "코스피"는 일곱 라벨 밖이라 enum에서 걸린다.
    errors = validate(LABEL_SCHEMA, {"label": "코스피"})
    assert errors == [
        "label: '코스피' is not one of ['IT과학', '경제', '사회', '생활문화', '세계', '스포츠', '정치']"
    ]


def test_wrong_key_reports_both_unexpected_and_missing():
    # {"name": "경제"}는 모르는 키 하나와 빠진 필수 키 하나, 두 가지가 틀렸다.
    assert validate(LABEL_SCHEMA, {"name": "경제"}) == [
        "unexpected argument 'name'",
        "missing required argument 'label'",
    ]


def test_type_mismatch_stops_before_enum():
    # 타입이 틀리면 enum은 보지 않는다. 한 자리에 오류 한 줄이면 모델이 고치기 쉽다.
    assert validate(WEATHER_SCHEMA, {"city": 1}) == ["city: expected string, got int"]


def test_bool_is_not_an_integer():
    # Python에서 True는 int의 하위 타입이지만 JSON에서는 boolean이다.
    schema = {"type": "integer"}
    assert validate(schema, True) == ["value: expected integer, got bool"]
    assert validate(schema, 3) == []


def test_number_accepts_int_and_float():
    # JSON의 number는 정수와 소수를 모두 받는다.
    assert validate({"type": "number"}, 3) == [] and validate({"type": "number"}, 0.95) == []


def test_array_items_are_checked_with_index():
    # 배열 원소의 오류는 자리 번호를 붙여 알려 준다.
    schema = {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}
    assert validate(schema, ["a", "c"]) == ["[1]: 'c' is not one of ['a', 'b']"]


def test_nested_object_paths_use_dots():
    # 안쪽 object의 키는 점으로 이은 경로로 알려 준다.
    schema = {
        "type": "object",
        "properties": {
            "to": {
                "type": "object",
                "properties": {"addr": {"type": "string"}},
                "required": ["addr"],
            }
        },
    }
    assert validate(schema, {"to": {}}) == ["missing required argument 'to.addr'"]


def test_additional_properties_allowed_by_default():
    # additionalProperties를 적지 않으면 모르는 키도 받는다. JSON Schema의 기본값이다.
    assert validate({"type": "object", "properties": {}}, {"x": 1}) == []
