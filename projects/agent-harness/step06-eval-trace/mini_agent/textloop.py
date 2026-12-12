"""글자 prompt로 도는 ReAct loop. 호출마다 입력과 출력의 token 수를 적는다.

step01~04의 loop는 메시지 목록을 chat template으로 보냈다. step05의 짝 글은 논문의 방식대로
prompt를 글자 하나로 이어 붙인다. 호출 i의 입력 = 머리(지시문·도구 설명·예시·질문) + 지금까지의 기록.
모델은 "Thought i: …\\nAction i: Tool[인자]\\n"을 쓰고, loop가 도구를 돌려 "Observation i: …\\n"을 붙인다.

token은 tiktoken o200k_base로 미리 잰 표(data/tokens.json의 "o200k_base" 구역)에서 찾는다.
짝 글이 o200k_base로 셌으므로 같은 수가 나온다.

참고: ReAct(Yao et al., 2022) https://arxiv.org/abs/2210.03629 의 HotpotQA prompt 꼴.
줄인 것: 정해진 step 수를 넘기면 답 없이 끝낸다. 논문처럼 마지막에 답을 강제로 받지 않는다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from mini_agent.tokens import O200K, TokenTable

# 모델 한 번 = prompt 글자를 받아 출력 글자를 돌려주는 함수.
TextLLM = Callable[[str], str]
# 글자 하나의 token 수를 세는 함수.
Counter = Callable[[str], int]

ACTION_LINE = re.compile(r"Action \d+: (\w+)\[(.*)\]")
FINISH = "Finish"
# 짝 글 예제에서 가장 긴 trial이 5 step이다. 여유를 두고 그 두 배 남짓으로 막는다.
TEXT_MAX_STEPS = 12


def o200k() -> Counter:
    """짝 글과 같은 tokenizer(o200k_base) 표로 세는 counter."""
    return TokenTable(encoding=O200K).count_text


@dataclass(frozen=True)
class TextCall:
    """LLM 호출 한 번의 기록. 단위는 token."""

    role: str
    prompt_tokens: int
    output_tokens: int


@dataclass
class TextRun:
    """loop 한 번의 결과.

    Attributes:
        calls: 호출마다의 기록. 호출 수는 len(calls).
        scratch: 머리 뒤에 쌓인 Thought·Action·Observation 글자.
        answer: Finish[답]의 답. 정해진 step 안에 Finish가 없으면 None.
    """

    calls: list[TextCall] = field(default_factory=list)
    scratch: str = ""
    answer: str | None = None

    @property
    def prompt_tokens(self) -> list[int]:
        """호출마다의 입력 token."""
        return [c.prompt_tokens for c in self.calls]


def call(llm: TextLLM, prompt: str, role: str, count: Counter) -> tuple[str, TextCall]:
    """모델을 한 번 부르고 입력·출력 token을 센다."""
    out = llm(prompt)
    return out, TextCall(role, count(prompt), count(out))


def run_text_react(
    llm: TextLLM,
    tools: Mapping[str, Callable[[str], str]],
    head: str,
    count: Counter,
    max_steps: int = TEXT_MAX_STEPS,
) -> TextRun:
    """head 뒤에 기록을 쌓으며 Finish가 나올 때까지 모델과 도구를 번갈아 부른다.

    Args:
        llm: prompt 글자 → "Thought i: …\\nAction i: Tool[인자]\\n".
        tools: 도구 이름 → 인자 글자를 받아 관측 글자를 돌려주는 함수.
        head: 호출마다 맨 앞에 다시 넣는 글자(지시문·도구 설명·예시·memory·질문).
        count: 글자 → token 수.
    """
    run = TextRun()
    for step in range(1, max_steps + 1):
        out, rec = call(llm, head + run.scratch, "actor", count)
        run.calls.append(rec)
        run.scratch += out
        match = ACTION_LINE.search(out)
        if match is None:
            run.scratch += f"Observation {step}: Action을 읽지 못했다.\n"
            continue
        name, arg = match.groups()
        if name == FINISH:
            run.answer = arg
            return run
        run.scratch += f"Observation {step}: {observe(tools, name, arg)}\n"
    return run


def observe(tools: Mapping[str, Callable[[str], str]], name: str, arg: str) -> str:
    """도구를 돌린다. 실패도 관측 글자로 돌려준다. 모델이 다음 Thought에서 읽고 고칠 수 있게."""
    if name not in tools:
        return f"없는 도구다: {name}"
    try:
        return tools[name](arg)
    except (KeyError, ValueError) as e:
        return f"오류: {e}"


def step_text(step: int, thought: str, action: str, arg: str) -> str:
    """모델 출력 한 번의 꼴. "Thought 1: …\\nAction 1: Price[사과]\\n"."""
    return f"Thought {step}: {thought}\nAction {step}: {action}[{arg}]\n"


def scripted(outputs: list[str]) -> TextLLM:
    """prompt와 상관없이 outputs를 차례로 내는 가짜 모델. 손으로 적은 trial에 쓴다."""
    replies = iter(outputs)
    return lambda prompt: next(replies)
