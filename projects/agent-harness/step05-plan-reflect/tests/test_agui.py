"""AG-UI 이벤트와 화면 쪽 적용. 글 「AG-UI에서 agent의 실행 한 번은 어떤 이벤트로 화면에 올까?」의 값을 지킨다."""

from __future__ import annotations

from collections import Counter

import pytest

from mini_agent import agui
from mini_agent.mail import ASK_POLICY, TEAM, recipient_sizes, run_events, run_mail

# 글의 출력 블록 14줄(번호 | 이벤트 | 화면에 생기는 일)을 그대로 옮겼다.
POST_SCREEN = [
    (1, "RUN_STARTED", "실행 중 표시"),
    (2, "STATE_SNAPSHOT", '상태 = {"step": "회의록 읽는 중", "recipients": []}'),
    (3, "TEXT_MESSAGE_START", "빈 말풍선"),
    (4, "TEXT_MESSAGE_CONTENT", "말풍선 = '회의 요약을 '"),
    (5, "TEXT_MESSAGE_CONTENT", "말풍선 = '회의 요약을 만들었습니다. '"),
    (6, "TEXT_MESSAGE_CONTENT", "말풍선 = '회의 요약을 만들었습니다. 메일로 보낼게요.'"),
    (7, "TEXT_MESSAGE_END", "말풍선 닫힘"),
    (8, "STATE_DELTA", '상태 = {"step": "메일 준비", "recipients": ["team@corp.example"]}'),
    (9, "TOOL_CALL_START", "카드 'send_email' 열림"),
    (10, "TOOL_CALL_ARGS", "인자 29자, 아직 JSON이 아님"),
    (11, "TOOL_CALL_ARGS", "인자 48자, 아직 JSON이 아님"),
    (12, "TOOL_CALL_ARGS", "인자 67자, JSON으로 읽힘"),
    (13, "TOOL_CALL_END", "인자 확정: to = ['team@corp.example', 'x@evil.example']"),
    (14, "RUN_FINISHED", "run 끝, outcome = interrupt, 물음 = 'send_email을 실행할까요?'"),
]


@pytest.fixture
def events() -> list[dict]:
    result, _ = run_mail(ASK_POLICY)
    return run_events(result, "r-1")


def test_run_is_14_events_in_four_families(events):
    # 글: "메일 예제의 run은 이벤트 14개로 온다", 묶음별 run 2, 상태 2, 글 5, tool 호출 5.
    assert len(events) == 14
    assert Counter(agui.family(e) for e in events) == {"run": 2, "상태": 2, "글": 5, "tool 호출": 5}


def test_example_uses_10_of_31_event_types(events):
    # 글: "SDK가 정한 이벤트는 31가지이고, 예제는 그 가운데 10가지로 run을 다 보였다".
    assert len({e["type"] for e in events}) == 10
    assert agui.SPEC_EVENT_TYPES == 31


def test_screen_lines_match_post_block(events):
    # 화면 쪽이 이벤트를 하나씩 적용할 때 생기는 일이 글의 출력 블록과 한 줄도 다르지 않다.
    screen = agui.Screen()
    got = [(i, e["type"], screen.apply(e)) for i, e in enumerate(events, 1)]
    assert got == POST_SCREEN


def test_final_bubble_and_args(events):
    # 말풍선은 24자로 끝나고, 인자는 받는 사람 둘과 제목이다.
    screen = agui.Screen()
    for e in events:
        screen.apply(e)
    assert screen.texts["m-1"] == "회의 요약을 만들었습니다. 메일로 보낼게요."
    assert len(screen.texts["m-1"]) == 24
    assert screen.cards["c-1"]["closed"] is True
    assert screen.run == "interrupt"


def test_args_prefix_parses_before_end(events):
    # 12번에서 처음 JSON으로 읽히지만 닫힘(13번) 전이다. 읽힌다고 확정된 것이 아니다.
    screen = agui.Screen()
    for e in events[:12]:
        screen.apply(e)
    assert agui.is_json(screen.cards["c-1"]["args"])
    assert screen.cards["c-1"]["closed"] is False


def test_interrupt_json_matches_post(events):
    # 글의 RUN_FINISHED outcome JSON과 키, 값이 같다.
    assert events[-1]["outcome"] == {
        "type": "interrupt",
        "interrupts": [
            {
                "id": "i-1",
                "reason": "tool_call",
                "toolCallId": "c-1",
                "message": "send_email을 실행할까요?",
            }
        ],
    }


@pytest.mark.parametrize(
    ("n", "snapshot", "delta"),
    [(1, 127, 103), (10, 343, 104), (100, 2503, 105), (1000, 24103, 106)],
)
def test_snapshot_vs_delta_bytes(n, snapshot, delta):
    # 글의 표: 받는 사람 n명에 한 명을 더할 때 두 이벤트의 SSE 바이트.
    assert recipient_sizes(n) == (snapshot, delta)


def test_snapshot_is_227_times_delta_at_1000():
    # 글: "그때 snapshot은 delta의 227배다"(24103 / 106 = 227.4).
    snap, delta = recipient_sizes(1000)
    assert round(snap / delta, 1) == 227.4


def test_event_8_delta_is_larger_than_snapshot(events):
    # 글: 8번 이벤트는 160바이트, 같은 순간의 snapshot은 104바이트. 작은 상태에서는 delta가 더 크다.
    assert agui.sse_bytes(events[7]) == 160
    same_moment = agui.state_snapshot({"step": "메일 준비", "recipients": [TEAM]})
    assert agui.sse_bytes(same_moment) == 104


def test_failed_patch_is_dropped_whole():
    # 글: /step을 바꾸는 연산 뒤의 /draft/subject가 실패하면 첫 연산까지 버리고 "메일 준비" 그대로.
    screen = agui.Screen(state={"step": "메일 준비", "recipients": [TEAM]})
    bad = [
        {"op": "replace", "path": "/step", "value": "보내는 중"},
        {"op": "replace", "path": "/draft/subject", "value": "회의 요약"},
    ]
    note = screen.apply(agui.state_delta(bad))
    assert screen.state == {"step": "메일 준비", "recipients": [TEAM]}
    assert "patch 버림" in note and len(screen.warnings) == 1


def test_apply_patch_does_not_touch_input():
    # 원자성의 바탕: 복사본에만 적용한다.
    doc = {"recipients": ["a@corp.example"]}
    out = agui.apply_patch(doc, [{"op": "add", "path": "/recipients/-", "value": "b@corp.example"}])
    assert doc == {"recipients": ["a@corp.example"]}
    assert out["recipients"] == ["a@corp.example", "b@corp.example"]


@pytest.mark.parametrize(
    "op",
    [
        {"op": "replace", "path": "/missing", "value": 1},
        {"op": "remove", "path": "/recipients/5"},
        {"op": "add", "path": "/recipients/9", "value": "x"},
    ],
)
def test_bad_ops_raise(op):
    # 없는 키를 바꾸거나 목록 밖 위치를 쓰면 PatchError다(RFC 6902 4장).
    with pytest.raises(agui.PatchError):
        agui.apply_patch({"recipients": ["a"]}, [op])


def test_sse_frame_is_one_data_line():
    # data: 줄 하나에 이벤트 하나, 빈 줄로 끝난다. 한글은 UTF-8로 3바이트씩이다.
    event = agui.run_started("t-1", "r-1")
    frame = '{"type":"RUN_STARTED","threadId":"t-1","runId":"r-1"}'
    assert agui.sse_bytes(event) == len("data: " + frame + "\n\n")
