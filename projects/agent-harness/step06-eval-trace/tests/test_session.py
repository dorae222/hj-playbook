"""세션 안의 목록. 「Agent는 왜 지난 세션의 일을 모를까?」의 37, 75, 113 / 45를 지킨다."""

from __future__ import annotations

from mini_agent.messages import system
from mini_agent.session import (
    BASE_SYSTEM,
    S1_TURNS,
    S2_TURNS,
    ChatSession,
    contains,
    s1_messages,
    session_llm,
)
from mini_agent.tokens import TokenTable
from mini_agent.two_sessions import run_s1


def test_s1_input_grows_every_call() -> None:
    s1 = run_s1(turns=3)
    assert s1.prompt_tokens == [37, 75, 113], (
        "글의 S1 세 호출 입력 token(Qwen3-8B template, 생각 끔)"
    )
    assert sum(s1.prompt_tokens) == 225, "세 호출에 모델이 읽은 입력의 합"


def test_s1_resends_whole_list() -> None:
    s1 = run_s1(turns=3)
    assert [len(m) for m in s1.sent] == [2, 4, 6], "호출마다 system과 앞 메시지 전부를 다시 보낸다"
    assert all(contains(m, "마포구") for m in s1.sent), "첫 턴의 말이 세 호출 모두의 입력에 있다"
    assert s1.sent[2][:4] == s1.sent[1][:4], "셋째 호출의 앞부분은 둘째 호출의 목록과 같다"


def test_new_session_starts_empty() -> None:
    s2 = ChatSession(session_llm())
    s2.say(S2_TURNS[0][0])
    assert s2.prompt_tokens == [45], "글의 3월 9일 첫 입력 45 token"
    assert not contains(s2.sent[0], "두 마리"), "새 세션의 입력에는 지난 세션의 말이 없다"
    assert not contains(s2.sent[0], "마포구"), "사는 곳도 없다"


def test_replies_follow_table() -> None:
    s1 = run_s1()
    replies = [m.content for m in s1.hist if m.role == "assistant"]
    assert replies == [a for _, a in S1_TURNS], "가짜 모델은 표의 응답을 그대로 낸다"


def test_whole_s1_transcript_cost() -> None:
    counter = TokenTable()
    head = [system(BASE_SYSTEM)]
    added = counter.count([*head, *s1_messages()]) - counter.count(head)
    assert added == 172, "S1 네 턴(메시지 8개)을 통째로 붙이면 172 token이 는다"
