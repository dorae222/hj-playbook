"""세션: 프로그램이 메시지 목록 하나를 쌓아 가며 모델을 부르는 한 단위의 대화.

모델은 호출 사이에 아무것도 남기지 않는다(stateless). 한 세션 안에서 대화가 이어지는 것은
프로그램이 지금까지의 목록 전체를 호출마다 다시 보내기 때문이다. 새 세션은 새 목록에서 시작하므로
지난 세션의 말은 입력에 없다. 이 모듈은 그 목록을 쥔 `ChatSession`과 글의 두 세션 예제를 둔다.

실제:
- Anthropic Messages API는 stateless라 대화 전체를 요청마다 보낸다:
  https://docs.claude.com/en/docs/build-with-claude/working-with-messages
- Qwen3 model card의 대화 예제도 history 전체에 새 user 메시지를 붙여 보낸다:
  https://huggingface.co/Qwen/Qwen3-8B
- CoALA(Sumers et al., TMLR 2024) "Language models are stateless": https://arxiv.org/abs/2309.02427

줄인 것: 응답 문장은 글에 정한 문장이다(모델 출력이 아니다). 가짜 모델은 질문만 보고 그 문장을 돌려준다.
그래서 기억이 없는 목록에서도 같은 답이 나온다. 이 단계가 재는 것은 답의 옳고 그름이 아니라
모델이 호출마다 읽는 입력이다. tool은 쓰지 않는다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from mini_agent.llm import LLM, FakeLLM, Rule, last
from mini_agent.loop import run_agent
from mini_agent.messages import Message, system, user
from mini_agent.tokens import TokenCounter, TokenTable

BASE_SYSTEM = "너는 사용자를 돕는 비서다."
S1_DATE = "3월 2일"
S2_DATE = "3월 9일"

# 3월 2일 세션(S1). 앞 세 턴은 「Agent는 왜 지난 세션의 일을 모를까?」, 넷째 턴과 셋째 응답은
# 「episodic, semantic, procedural 메모리는 Agent에서 각각 무엇일까?」가 더한 것이다.
S1_TURNS: tuple[tuple[str, str], ...] = (
    ("나는 서울 마포구에 살아.", "마포구에 사시는군요. 무엇을 도와드릴까요?"),
    ("고양이 두 마리를 키워.", "고양이 두 마리와 지내시는군요."),
    ("고양이 사료 살 곳 추천해 줘.", "망원동 반려동물 용품점 두 곳과 온라인 몰 세 곳을 추천해요."),
    ("너무 많아. 앞으로 추천은 두 곳만 해 줘.", "알겠어요. 앞으로는 두 곳만 추천할게요."),
)
# 3월 9일 새 세션(S2). 첫 질문은 두 글에 같다. 셋째 응답은 글에 없어 이 저장소가 정했다(입력 수에는 들지 않는다).
S2_TURNS: tuple[tuple[str, str], ...] = (
    ("우리 집 고양이가 몇 마리라고 했지?", "고양이 두 마리라고 하셨어요."),
    (
        "지난번에 추천해 준 동네 가게가 어디였지?",
        "3월 2일에 망원동 반려동물 용품점 두 곳을 추천했어요.",
    ),
    ("그럼 고양이 모래 살 곳 추천해 줘.", "망원동 반려동물 용품점 두 곳을 추천해요."),
)

# 호출마다 목록 앞부분을 만드는 함수. 질문을 받아 system 같은 메시지들을 돌려준다(메모리를 넣는 자리).
Head = Callable[[str], list[Message]]


def fixed_head(messages: Sequence[Message]) -> Head:
    """질문과 상관없이 늘 같은 앞부분."""
    return lambda _question: list(messages)


@dataclass
class ChatSession:
    """세션 하나. 이번 세션의 대화(hist)를 쥐고, 호출마다 head + hist 전체를 모델에 보낸다.

    Attributes:
        llm: 부를 모델.
        head: 질문을 받아 목록 앞부분을 만드는 함수. 기본은 system 메시지 하나다.
        hist: 이번 세션의 user, assistant 메시지. 세션이 끝나면 이 목록과 함께 버려진다.
        prompt_tokens: 호출마다 모델이 읽은 입력 token 수.
        sent: 호출마다 모델에 보낸 목록. 무엇이 입력에 들었는지 확인할 때 본다.
    """

    llm: LLM
    head: Head = field(default_factory=lambda: fixed_head([system(BASE_SYSTEM)]))
    hist: list[Message] = field(default_factory=list)
    prompt_tokens: list[int] = field(default_factory=list)
    sent: list[list[Message]] = field(default_factory=list)

    def say(self, text: str) -> str:
        """사용자 말 하나를 붙이고 모델을 한 번 부른다. 응답도 목록 끝에 붙인다."""
        self.hist.append(user(text))
        messages = [*self.head(text), *self.hist]
        result = run_agent(self.llm, [], messages)
        self.sent.append(messages)
        self.prompt_tokens.append(result.calls[0].prompt_tokens)
        self.hist.append(result.messages[-1])
        return result.answer or ""


def reply_rules(turns: Sequence[tuple[str, str]]) -> list[Rule]:
    """마지막 user 메시지를 보고 정해 둔 응답을 돌려주는 응답 표."""
    table = dict(turns)
    return [
        Rule(
            f"질문 → {answer[:12]}",
            lambda ms, q=question: last(ms).role == "user" and last(ms).content == q,
            lambda ms, a=answer: (a, []),
        )
        for question, answer in table.items()
    ]


def session_llm(counter: TokenCounter | None = None) -> FakeLLM:
    """두 세션의 질문에 답하는 가짜 모델. token은 Qwen3 tokenizer로 미리 잰 표로 센다."""
    return FakeLLM(reply_rules([*S1_TURNS, *S2_TURNS]), counter or TokenTable())


def s1_messages(turns: int = len(S1_TURNS)) -> list[Message]:
    """S1의 앞 turns턴을 user, assistant 메시지로 편 목록(system 없음)."""
    return [m for u, a in S1_TURNS[:turns] for m in (user(u), Message("assistant", a))]


def contains(messages: Sequence[Message], word: str) -> bool:
    """목록의 어느 메시지에든 word가 들어 있는가. 모델이 그 말을 읽을 수 있었는지의 판정이다."""
    return any(word in m.content for m in messages)
