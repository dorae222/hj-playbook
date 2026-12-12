"""OpenAI 호환 서버(vLLM 등)를 agent loop의 모델 자리에 끼우는 client.

FakeLLM과 같은 complete(messages, tools) -> Completion을 낸다. 그래서 run_agent, trace, 채점 코드는
하나도 바꾸지 않고 가짜 모델 대신 실제 모델을 돌릴 수 있다. 서버 쪽에서 할 일은 tool call parser를
켜는 것이다(vLLM: --enable-auto-tool-choice --tool-call-parser hermes). 켜지 않으면 모델이 쓴
<tool_call> 글자가 content로 와서 agent는 답으로 읽는다(step02).

모델이 쓴 arguments가 JSON이 아니면 {"_raw": 글자}로 둔다. 그러면 schema 검사가 실패해 모델에게
오류 메시지가 간다. 모델이 다음 호출에서 고칠 기회를 얻는다.

실제: OpenAI Python SDK의 chat.completions.create와 vLLM의 OpenAI 호환 서버.
https://docs.vllm.ai/en/v0.34.0/features/tool_calling.html
Qwen3의 thinking을 끄는 chat_template_kwargs는 Qwen3 모델 카드의 vLLM 예를 따랐다.
https://huggingface.co/Qwen/Qwen3-8B
줄인 것: streaming, 재시도, 시간 제한 처리는 없다. openai 패키지는 이 파일을 쓸 때만 필요하다.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from mini_agent.llm import Completion
from mini_agent.messages import Message, ToolCall
from mini_agent.tools import Tool

# 실제: Qwen3 모델 카드가 non-thinking 모드에 권하는 sampling 값.
QWEN3_NON_THINKING: dict[str, Any] = {"temperature": 0.7, "top_p": 0.8}
QWEN3_EXTRA_BODY: dict[str, Any] = {
    "top_k": 20,
    "chat_template_kwargs": {"enable_thinking": False},
}


def parse_arguments(text: str) -> dict[str, Any]:
    """모델이 쓴 arguments 글자를 dict로. JSON object가 아니면 {"_raw": 글자}."""
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {"_raw": text}
    return value if isinstance(value, dict) else {"_raw": text}


def to_message(choice_message: Any) -> Message:
    """SDK의 응답 message 객체를 이 프로젝트의 Message로."""
    calls = tuple(
        ToolCall(c.id, c.function.name, parse_arguments(c.function.arguments))
        for c in (choice_message.tool_calls or [])
    )
    return Message("assistant", choice_message.content or "", tool_calls=calls)


@dataclass
class OpenAICompatLLM:
    """OpenAI 호환 서버를 부르는 모델.

    Attributes:
        client: openai.OpenAI 객체. 테스트에서는 같은 꼴의 가짜를 넣는다.
        model: 서버에 띄운 모델 이름.
        sampling: temperature, top_p 같은 create의 인자.
        extra_body: SDK가 모르는 서버 쪽 인자(top_k, chat_template_kwargs).
        raw: 호출마다 받은 응답의 dict. 무엇이 왔는지 기록에 남길 때 쓴다.
    """

    client: Any
    model: str
    sampling: dict[str, Any] = field(default_factory=lambda: dict(QWEN3_NON_THINKING))
    extra_body: dict[str, Any] = field(default_factory=lambda: dict(QWEN3_EXTRA_BODY))
    raw: list[dict[str, Any]] = field(default_factory=list)

    def complete(self, messages: Sequence[Message], tools: Sequence[Tool]) -> Completion:
        """서버를 한 번 부르고, 서버가 센 usage를 그대로 token 수로 쓴다."""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[m.to_openai() for m in messages],
            tools=[t.to_openai() for t in tools] or None,
            extra_body=self.extra_body,
            **self.sampling,
        )
        if hasattr(resp, "model_dump"):
            self.raw.append(resp.model_dump())
        usage = resp.usage
        return Completion(
            to_message(resp.choices[0].message), usage.prompt_tokens, usage.completion_tokens
        )


def connect(base_url: str, model: str, api_key: str = "EMPTY") -> OpenAICompatLLM:
    """서버 주소와 모델 이름으로 client를 만든다. vLLM은 api_key를 보지 않으므로 아무 글자나 된다."""
    from openai import OpenAI  # 이 모드에서만 필요한 패키지라 여기서 읽는다.

    return OpenAICompatLLM(OpenAI(base_url=base_url, api_key=api_key), model)
