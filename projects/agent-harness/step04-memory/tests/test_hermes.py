"""Qwen3 chat template(render_qwen3)과 hermes parser(parse_hermes)가 글의 글자를 그대로 만드는지."""

from mini_agent.hermes import parse_hermes, parse_none, render_completion, render_qwen3
from mini_agent.messages import Message, ToolCall, system, user
from mini_agent.weather import HARMONY_COMPLETION, QUESTION, first_calls, weather_tool

# 글의 01_render 출력: tools를 넣고 렌더한 Qwen3 prompt 전체.
POST_PROMPT_WITH_TOOLS = (
    "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    '{"type": "function", "function": {"name": "get_weather", "description": "도시의 현재 기온을 돌려준다.", '
    '"parameters": {"type": "object", "properties": {"city": {"type": "string", "enum": ["Seoul", "Tokyo"]}, '
    '"unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"], '
    '"additionalProperties": false}}}\n</tools>\n\n'
    "For each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
    "<|im_start|>user\n서울과 도쿄의 기온 차이는?<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
# 글의 02_generate_qwen 출력: Qwen3-0.6B의 첫 생성(멈춤 token 포함).
POST_FIRST_GENERATION = (
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Seoul"}}\n</tool_call>\n'
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call><|im_end|>'
)
# 글의 02_generate_qwen 출력: 둘째 호출의 prompt에서 user 질문 뒤.
POST_SECOND_PROMPT_TAIL = (
    "<|im_start|>user\n서울과 도쿄의 기온 차이는?<|im_end|>\n<|im_start|>assistant\n"
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Seoul"}}\n</tool_call>\n'
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call><|im_end|>\n'
    '<|im_start|>user\n<tool_response>\n{"city": "Seoul", "temp": 22, "unit": "celsius"}\n</tool_response>\n'
    '<tool_response>\n{"city": "Tokyo", "temp": 18, "unit": "celsius"}\n</tool_response><|im_end|>\n'
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


def _second_call_messages() -> list[Message]:
    calls = (
        ToolCall("call_1", "get_weather", {"city": "Seoul"}),
        ToolCall("call_2", "get_weather", {"city": "Tokyo"}),
    )
    return [
        user(QUESTION),
        Message("assistant", "", tool_calls=calls),
        Message("tool", '{"city": "Seoul", "temp": 22, "unit": "celsius"}', tool_call_id="call_1"),
        Message("tool", '{"city": "Tokyo", "temp": 18, "unit": "celsius"}', tool_call_id="call_2"),
    ]


def test_prompt_with_tools_matches_post_character_for_character():
    # tool 정의는 한 줄 JSON으로, 한글은 그대로(ensure_ascii=False), 구분자는 ", "와 ": "로 들어간다.
    assert render_qwen3([user(QUESTION)], [weather_tool().to_openai()]) == POST_PROMPT_WITH_TOOLS


def test_prompt_without_tools_has_no_system_turn():
    # tools도 system 메시지도 없으면 system 차례가 생기지 않는다.
    assert render_qwen3([user(QUESTION)]) == (
        "<|im_start|>user\n서울과 도쿄의 기온 차이는?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_system_message_goes_before_tools_block():
    # FACTCHECK-2 #10: system 메시지가 있으면 새 차례를 만들지 않고 그 내용 뒤에 # Tools를 붙인다.
    text = render_qwen3([system("짧게 답한다."), user(QUESTION)], [weather_tool().to_openai()])
    assert text.startswith("<|im_start|>system\n짧게 답한다.\n\n# Tools\n")
    assert text.count("<|im_start|>system") == 1


def test_model_output_matches_post_generation():
    # 모델이 낸 호출 두 개는 `<tool_call>` 블록 두 개다. 멈춤 token을 붙이면 글의 생성 글자와 같다.
    assert render_completion("", first_calls()) + "<|im_end|>" == POST_FIRST_GENERATION


def test_tool_results_are_grouped_into_one_user_turn():
    # 이어진 tool 결과 두 개는 user 차례 하나 안의 <tool_response> 두 개가 된다.
    assert render_qwen3(_second_call_messages(), [weather_tool().to_openai()]).endswith(
        POST_SECOND_PROMPT_TAIL
    )


def test_hermes_reads_two_calls_and_no_content():
    # 글: tool_calls 두 개, content는 None.
    parsed = parse_hermes(render_completion("", first_calls()))
    assert parsed.content is None
    assert [(c.id, c.name, c.arguments) for c in parsed.tool_calls] == [
        ("call_1", "get_weather", {"city": "Seoul"}),
        ("call_2", "get_weather", {"city": "Tokyo"}),
    ]


def test_hermes_keeps_text_before_first_tag_as_content():
    # 첫 <tool_call> 앞의 글자는 content로 남는다.
    parsed = parse_hermes('먼저 볼게요.\n<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>')
    assert parsed.content == "먼저 볼게요.\n" and len(parsed.tool_calls) == 1


def test_hermes_reads_unclosed_tag_to_the_end():
    # 정규식의 둘째 갈래: 닫는 태그가 없으면 글자 끝까지를 JSON으로 읽는다.
    parsed = parse_hermes('<tool_call>\n{"name": "f", "arguments": {"x": 1}}')
    assert [(c.name, c.arguments) for c in parsed.tool_calls] == [("f", {"x": 1})]


def test_broken_json_returns_whole_text_as_content():
    # JSON이 깨지면 호출을 하나도 만들지 않고 글자 전체를 content로 돌려준다(vLLM의 except 분기).
    text = '<tool_call>\n{"name": "f", "arguments": {"x": }\n</tool_call>'
    assert parse_hermes(text).tool_calls == () and parse_hermes(text).content == text


def test_harmony_text_through_hermes_finds_nothing():
    # 글: gpt-oss의 생성 텍스트를 hermes 규칙에 넣으면 tool call 0개, 210자 전체가 content.
    parsed = parse_hermes(HARMONY_COMPLETION)
    assert parsed.tool_calls == ()
    assert len(HARMONY_COMPLETION) == 210
    assert parsed.content == HARMONY_COMPLETION


def test_no_parser_returns_qwen_calls_as_plain_text():
    # parser를 켜지 않은 서버는 모델이 맞게 쓴 호출도 글자로만 돌려준다.
    text = render_completion("", first_calls())
    assert parse_none(text).tool_calls == () and parse_none(text).content == text


def test_ids_continue_from_first_id():
    # 서버는 호출마다 새 id를 붙인다. 둘째 생성의 호출은 앞 번호 다음부터 센다.
    parsed = parse_hermes(render_completion("", first_calls()), first_id=3)
    assert [c.id for c in parsed.tool_calls] == ["call_3", "call_4"]
