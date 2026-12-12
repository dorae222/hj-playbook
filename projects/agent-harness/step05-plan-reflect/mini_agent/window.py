"""context window: 모델이 한 번에 다루는 token의 한도와, 넘칠 때 목록을 줄이는 두 방법.

목록은 한도 안에 들어야 보낼 수 있다. 줄이는 방법 둘을 견준다.
- truncation: system을 두고 가장 오래된 턴(사용자 말과 그 응답)부터 뺀다. 뺀 턴의 말은 모델에게 없다.
- compaction: 오래된 턴을 요약 한 덩어리로 바꾼다. 요약을 만드느라 모델을 한 번 더 부른다.

실제:
- Anthropic 「Context windows」: 한도에는 출력 token도 들고, 넘치면 앞에서부터 밀어낸다:
  https://docs.claude.com/en/docs/build-with-claude/context-windows
- MemGPT(Packer et al., 2023)는 queue에서 밀려나는 메시지를 recursive summary로 남긴다:
  https://arxiv.org/abs/2310.08560
- Qwen3-8B의 config.json max_position_embeddings와 model card의 입력·출력 배분:
  https://huggingface.co/Qwen/Qwen3-8B

줄인 것: 요약은 가짜 모델이 정해 둔 문장을 돌려준다(SUMMARY_TEXT). 실제로는 LLM이 쓰며 빠뜨리거나
틀리게 적을 수 있다. 한도는 손으로 따라가도록 100 token으로 줄였다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from mini_agent.hermes import render_qwen3
from mini_agent.llm import FakeLLM, Rule, last
from mini_agent.messages import Message, system, user
from mini_agent.tokens import TokenTable

# 손으로 따라가는 설명용 한도. 실제 모델의 한도는 아래 값들이다.
DEMO_WINDOW = 100
# 실제: Qwen3-8B config.json의 max_position_embeddings.
QWEN3_8B_MAX_POSITION = 40_960
# 실제: Qwen3-8B model card. 40,960 가운데 32,768을 출력 자리로, 8,192를 보통의 입력 자리로 잡았다.
QWEN3_8B_OUTPUT_RESERVE = 32_768
QWEN3_8B_PROMPT_BUDGET = 8_192

SUMMARIZE_INSTRUCTION = "다음 대화에서 사용자에 대한 사실만 한 줄씩 남겨 요약해라."
SUMMARY_TEXT = "- 사는 곳: 서울 마포구"
SUMMARY_HEADER = "[앞 대화 요약]"


def message_costs(messages: Sequence[Message], counter: TokenTable) -> list[int]:
    """메시지 하나가 prompt에 더하는 token 수(역할 표시 포함).

    앞부분을 공유하는 두 렌더링(i개, i+1개, 둘 다 generation prompt 없이)의 차이로 센다.
    주의: Qwen3 template은 마지막 질문 뒤의 assistant에만 빈 생각 블록(4 token)을 붙인다. 그래서 이 셈에서
    assistant는 4 token 많게, 그다음 user는 4 token 적게 잡힌다. 합은 실제와 같지만 턴 하나를 빼는 셈에는
    오차가 난다. 글의 "첫 턴 41 token을 빼면 72"가 이 셈이고, 실제로 자른 목록을 렌더하면 37을 빼 76이다.
    """
    sizes = [0] + [
        counter.count_text(render_qwen3(messages[: i + 1], add_generation_prompt=False))
        for i in range(len(messages))
    ]
    return [b - a for a, b in zip(sizes, sizes[1:], strict=False)]


def estimate_without_turns(
    messages: Sequence[Message], drop_turns: int, counter: TokenTable
) -> int:
    """메시지별 수를 더하는 셈으로, 앞 drop_turns턴을 뺀 입력을 어림한다(글의 방식).

    messages는 [system, u, a, …, u] 꼴이다. 렌더하지 않고 message_costs와 generation prompt를 더한다.
    """
    costs = message_costs(messages, counter)
    kept = costs[:1] + costs[1 + 2 * drop_turns :]
    return sum(kept) + generation_prompt_cost(counter)


def generation_prompt_cost(counter: TokenTable) -> int:
    """응답 차례를 여는 표시(<|im_start|>assistant와 빈 생각 블록)의 token 수."""
    return counter.count_text(render_qwen3([], add_generation_prompt=True))


@dataclass(frozen=True)
class Fitted:
    """한도에 맞춘 결과.

    Attributes:
        messages: 모델에 보낼 목록.
        dropped: 목록에서 뺀 턴(user, assistant 메시지 쌍)들.
        before: 줄이기 전 입력 token 수.
        after: 줄인 뒤 입력 token 수.
        extra_calls: 줄이느라 더 부른 모델 호출(compaction의 요약).
        extra_tokens: 그 호출들이 읽은 입력 token 수.
    """

    messages: list[Message]
    dropped: list[tuple[Message, Message]]
    before: int
    after: int
    extra_calls: int = 0
    extra_tokens: int = 0


def split_turns(
    messages: Sequence[Message],
) -> tuple[Message, list[tuple[Message, Message]], Message]:
    """[system, u, a, u, a, …, u]를 system, 끝난 턴들, 마지막 질문으로 나눈다."""
    head, body, question = messages[0], list(messages[1:-1]), messages[-1]
    if head.role != "system" or question.role != "user" or len(body) % 2:
        raise ValueError("목록은 system, (user, assistant) 쌍들, 마지막 user여야 한다")
    return head, [(body[i], body[i + 1]) for i in range(0, len(body), 2)], question


def truncate_oldest(messages: Sequence[Message], limit: int, counter: TokenTable) -> Fitted:
    """system과 마지막 질문은 두고, 한도 안에 들 때까지 가장 오래된 턴부터 뺀다."""
    head, turns, question = split_turns(messages)
    before = counter.count(messages)
    dropped: list[tuple[Message, Message]] = []
    kept = list(messages)
    while counter.count(kept) > limit and turns:
        dropped.append(turns.pop(0))
        kept = [head, *[m for t in turns for m in t], question]
    return Fitted(kept, dropped, before, counter.count(kept))


def summarizer(counter: TokenTable) -> FakeLLM:
    """요약을 맡는 가짜 모델. 요약 지시를 받으면 정해 둔 요약을 낸다."""
    rule = Rule(
        "요약 지시 → 요약",
        lambda ms: last(ms).content.startswith(SUMMARIZE_INSTRUCTION),
        lambda ms: (SUMMARY_TEXT, []),
    )
    return FakeLLM([rule], counter)


def compact_oldest(
    messages: Sequence[Message], limit: int, counter: TokenTable, keep_turns: int = 1
) -> Fitted:
    """한도를 넘으면 마지막 keep_turns턴만 남기고 앞 턴들을 요약해 system 끝에 붙인다."""
    head, turns, question = split_turns(messages)
    before = counter.count(messages)
    if before <= limit:
        return Fitted(list(messages), [], before, before)
    cut = max(len(turns) - keep_turns, 0)
    old, recent = turns[:cut], turns[cut:]
    transcript = "\n".join(f"{m.role}: {m.content}" for t in old for m in t)
    request = [user(f"{SUMMARIZE_INSTRUCTION}\n\n{transcript}")]
    done = summarizer(counter).complete(request, [])
    new_head = system(f"{head.content}\n\n{SUMMARY_HEADER}\n{done.message.content}")
    kept = [new_head, *[m for t in recent for m in t], question]
    return Fitted(kept, old, before, counter.count(kept), 1, done.prompt_tokens)


def mean_turn_cost(messages: Sequence[Message], counter: TokenTable) -> float:
    """끝난 턴(사용자 말과 응답) 하나에 드는 token의 평균. 글의 셈(message_costs)을 쓴다.

    셋째 호출 목록이면 턴 둘이 41, 34 token이라 37.5다. 실제 렌더 차이로 세면 38이 나온다(생각 블록 4 token 때문).
    """
    costs = message_costs(messages, counter)
    # 첫 칸은 system, 마지막 칸은 아직 답이 없는 질문이다. 그 사이를 둘씩 묶으면 턴이다.
    body = costs[1:-1]
    turns = [body[i] + body[i + 1] for i in range(0, len(body), 2)]
    return sum(turns) / len(turns)


def turns_that_fit(budget: int, fixed: int, per_turn: float) -> int:
    """한 턴에 per_turn token이 드는 대화가 budget 안에 몇 턴 들어가는가(fixed는 system 등)."""
    return math.floor((budget - fixed) / per_turn)
