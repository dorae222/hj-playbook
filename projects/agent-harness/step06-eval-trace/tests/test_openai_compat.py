"""OpenAI 호환 client가 서버 응답을 Message와 Completion으로 옮기는지. 서버 없이 가짜 client로 본다."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

from mini_agent.loop import run_agent
from mini_agent.messages import system, user
from mini_agent.openai_compat import OpenAICompatLLM, parse_arguments
from mini_agent.served_eval import TASKS, run_trials, score_log, served_pass_k
from mini_agent.trace import read_jsonl, tool_uses
from mini_agent.weather_eval import SYSTEM, weather_tools


def _resp(content: str, calls: list[tuple[str, str]], prompt: int, completion: int) -> NS:
    """chat.completions.create가 돌려주는 객체와 같은 꼴."""
    tool_calls = [
        NS(id=f"call-{i}", function=NS(name=name, arguments=args))
        for i, (name, args) in enumerate(calls)
    ]
    message = NS(content=content, tool_calls=tool_calls or None)
    return NS(
        choices=[NS(message=message)], usage=NS(prompt_tokens=prompt, completion_tokens=completion)
    )


class FakeClient:
    """정해 둔 응답을 차례로 돌려주고, 받은 요청을 적어 둔다."""

    def __init__(self, responses: list[NS]) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs) -> NS:
        self.requests.append(kwargs)
        return self.responses.pop(0)


def seoul_client() -> FakeClient:
    return FakeClient(
        [
            _resp("", [("get_weather", '{"city": "Seoul"}')], 250, 20),
            _resp("서울은 18도, 부분적으로 흐림입니다.", [], 300, 15),
        ]
    )


def test_parse_arguments_keeps_bad_json_raw():
    # JSON이 아니면 버리지 않고 _raw로 남긴다. schema 검사가 실패해 모델에게 오류로 돌아간다.
    assert parse_arguments('{"city": "Seoul"}') == {"city": "Seoul"}
    assert parse_arguments("{city: Seoul}") == {"_raw": "{city: Seoul}"}
    assert parse_arguments('["Seoul"]') == {"_raw": '["Seoul"]'}
    assert parse_arguments("") == {}


def test_loop_runs_on_openai_compatible_client():
    # run_agent를 바꾸지 않고 모델 자리만 바꿔 끼운다. token 수는 서버가 센 usage를 그대로 쓴다.
    client = seoul_client()
    llm = OpenAICompatLLM(client, "Qwen/Qwen3-8B")
    run = run_agent(llm, weather_tools(), [system(SYSTEM), user("서울 날씨 알려줘")])
    assert run.answer == "서울은 18도, 부분적으로 흐림입니다."
    assert run.prompt_tokens == [250, 300]
    assert run.completion_tokens == [20, 15]
    assert run.tools_called() == ["get_weather"]


def test_request_carries_tools_and_qwen3_settings():
    # tools는 OpenAI 꼴로, thinking 끄기와 top_k는 extra_body로 간다.
    client = seoul_client()
    run_agent(
        OpenAICompatLLM(client, "m"), weather_tools(), [system(SYSTEM), user("서울 날씨 알려줘")]
    )
    first, second = client.requests
    assert [t["function"]["name"] for t in first["tools"]] == ["get_weather", "get_location"]
    assert first["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert first["temperature"] == 0.7 and first["top_p"] == 0.8
    # 둘째 요청에는 tool 결과가 tool_call_id와 함께 붙는다.
    assert second["messages"][-1]["role"] == "tool"
    assert second["messages"][-1]["tool_call_id"] == "call-0"


def test_run_trials_writes_trace_that_scores_offline(tmp_path: Path):
    # 돌리는 쪽과 채점하는 쪽은 파일 하나로만 이어진다.
    out = tmp_path / "trials.jsonl"
    client = FakeClient([r for _ in range(2) for r in seoul_client().responses])
    written = run_trials(OpenAICompatLLM(client, "m"), TASKS[:1], trials=2, out=out)
    assert written == 2 * 4  # trial마다 chat 2, execute_tool 1, invoke_agent 1
    assert [u.short() for u in tool_uses(read_jsonl(out))] == ["get_weather(city=Seoul)"] * 2
    scores = score_log(out, TASKS[:1])
    assert [s.success for s in scores["t1"]] == [True, True]
    assert served_pass_k(scores, 2) == 1.0
