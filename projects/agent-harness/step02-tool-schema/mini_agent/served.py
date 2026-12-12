"""서빙 엔진 안쪽을 흉내 낸 모델: prompt 글자를 만들고, 생성 글자를 parser로 메시지로 바꾼다.

FakeLLM은 메시지를 바로 낸다. 실제 서버 안에서는 세 일이 차례로 일어난다.
1. chat template이 messages와 tools를 prompt 글자 하나로 만든다(render_qwen3).
2. 모델이 그 뒤를 이어 글자를 생성한다. 여기서는 정해 둔 글자를 돌려주는 함수가 그 자리다.
3. tool call parser가 생성 글자에서 호출을 찾아 content와 tool_calls로 나눈다(parse_hermes).
parser를 잘못 고르면 3에서 호출을 하나도 찾지 못한다. 모델은 맞게 썼는데 agent는 답으로 읽는다.

실제: vLLM의 `--enable-auto-tool-choice --tool-call-parser hermes`.
https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/tool_calling.md
줄인 것: 생성 자체(logits, sampling)와 스트리밍은 없다. 생성 글자는 표에서 꺼낸다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from mini_agent.hermes import IM_END, Parsed, parse_hermes, render_qwen3, to_message
from mini_agent.llm import Completion
from mini_agent.messages import Message
from mini_agent.tokens import TokenTable
from mini_agent.tools import Tool

# 메시지 목록을 받아 모델이 생성했을 글자를 돌려준다. 멈춤 token(<|im_end|>)은 넣지 않는다.
Generate = Callable[[Sequence[Message]], str]
# 생성 글자와 첫 호출 번호를 받아 content와 tool_calls로 나눈다.
Parser = Callable[[str, int], Parsed]


@dataclass
class ServedLLM:
    """template → 생성 → parser를 차례로 거치는 모델.

    Attributes:
        generate: 생성 글자를 내는 가짜 모델.
        parser: 서버에 켜 둔 tool call parser. parse_hermes 또는 parse_none.
        counter: prompt와 생성 글자의 token 수를 세는 표.
        prompts: 호출마다 만든 prompt 글자. 무엇이 모델에 들어갔는지 볼 때 쓴다.
        outputs: 호출마다의 생성 글자.
    """

    generate: Generate
    parser: Parser = parse_hermes
    counter: TokenTable = field(default_factory=TokenTable)
    prompts: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    _next_id: int = 1

    def complete(self, messages: Sequence[Message], tools: Sequence[Tool]) -> Completion:
        """prompt를 만들고, 생성 글자를 parser로 읽어 assistant 메시지로 돌려준다."""
        prompt = render_qwen3(messages, [t.to_openai() for t in tools])
        text = self.generate(messages)
        parsed = self.parser(text, self._next_id)
        self._next_id += len(parsed.tool_calls)
        self.prompts.append(prompt)
        self.outputs.append(text)
        # 생성 token에는 멈춤 token 하나가 들어간다. 서버의 usage.completion_tokens도 그렇게 센다.
        generated = self.counter.count_text(text + IM_END)
        return Completion(to_message(parsed), self.counter.count_text(prompt), generated)
