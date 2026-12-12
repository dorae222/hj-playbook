"""글자로 돌리는 ReAct loop: Thought와 Action을 받아 Observation을 붙인다.

tool calling API가 생기기 전에는 모델이 글자로 "Action 1: Search[…]"를 쓰고, 프로그램이 그 줄을
정규식으로 읽어 tool을 돌렸다. 결과는 "Observation 1: …" 줄로 prompt 끝에 붙인다.
prompt가 호출마다 길어지는 것은 메시지 목록을 쓰는 loop와 같다.

실제: ReAct 논문(Yao et al., ICLR 2023, arXiv:2210.03629) Appendix C.1의 HotpotQA 예시 궤적.
https://arxiv.org/abs/2210.03629
줄인 것: search는 Wikipedia API가 아니라 예시의 Observation 두 문장을 담은 dict다.
모델 자리에는 논문 예시의 Thought·Action을 차례로 내는 함수를 둔다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

# 논문이 HotpotQA에서 둔 최대 step 수.
REACT_MAX_STEPS = 7

# "Action 3: Finish[Arthur's Magazine]"에서 이름과 인자를 뽑는다.
ACTION_RE = re.compile(r"Action \d+: (\w+)\[(.*)\]")


@dataclass
class TextRun:
    """글자 ReAct 실행 한 번의 결과.

    Attributes:
        answer: Finish[…]의 인자. 최대 step에 닿으면 None.
        prompt: 끝났을 때의 prompt 전체.
        prompt_chars: 호출마다 모델에 보낸 prompt 길이(글자 수).
        searches: 실행한 tool 호출 수.
    """

    answer: str | None
    prompt: str
    prompt_chars: list[int] = field(default_factory=list)
    searches: int = 0


def run_react_text(
    llm: Callable[[str], str],
    tools: Mapping[str, Callable[[str], str]],
    question: str,
    max_steps: int = REACT_MAX_STEPS,
) -> TextRun:
    """prompt에 Thought·Action·Observation을 쌓으며 Finish가 나올 때까지 돈다."""
    run = TextRun(answer=None, prompt=f"Question: {question}\n")
    for step in range(1, max_steps + 1):
        run.prompt_chars.append(len(run.prompt))
        out = llm(run.prompt)
        run.prompt += out + "\n"
        match = ACTION_RE.search(out)
        if match is None:
            # Action 줄을 못 읽으면 그 사실을 Observation으로 알려 준다.
            run.prompt += f"Observation {step}: Invalid action.\n"
            continue
        name, arg = match.groups()
        if name == "Finish":
            run.answer = arg
            return run
        run.searches += 1
        run.prompt += f"Observation {step}: {tools[name](arg)}\n"
    return run


# ---- 논문 예시: "Which magazine was started first …" ----

HOTPOT_QUESTION = "Which magazine was started first Arthur's Magazine or First for Women?"

HOTPOT_WIKI = {
    "Arthur's Magazine": "Arthur's Magazine (1844-1846) was an American literary periodical "
    "published in Philadelphia in the 19th century.",
    "First for Women": "First for Women is a woman's magazine published by Bauer Media Group "
    "in the USA.[1] The magazine was started in 1989.",
}

# 모델 출력 자리: 호출 한 번에 Thought 하나와 Action 하나.
HOTPOT_SCRIPT = [
    "Thought 1: I need to search Arthur's Magazine and First for Women, "
    "and find which was started first.\n"
    "Action 1: Search[Arthur's Magazine]",
    "Thought 2: Arthur's Magazine was started in 1844. I need to search First for Women next.\n"
    "Action 2: Search[First for Women]",
    "Thought 3: First for Women was started in 1989. 1844 (Arthur's Magazine) < 1989 "
    "(First for Women), so Arthur's Magazine was started first.\n"
    "Action 3: Finish[Arthur's Magazine]",
]


def scripted(outputs: list[str]) -> Callable[[str], str]:
    """prompt와 상관없이 outputs를 차례로 내는 가짜 모델."""
    replies = iter(outputs)
    return lambda prompt: next(replies)


def search(entity: str) -> str:
    """예시의 Wikipedia 대신 쓰는 dict 검색."""
    return HOTPOT_WIKI.get(entity, f"Could not find [{entity}].")


def run_hotpot_example() -> TextRun:
    """논문 예시 궤적을 그대로 돌린다."""
    return run_react_text(scripted(HOTPOT_SCRIPT), {"Search": search}, HOTPOT_QUESTION)
