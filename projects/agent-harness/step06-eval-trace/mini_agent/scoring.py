"""ADK eval의 기본 점수 두 개: tool 호출 점수와 답 점수(ROUGE-1).

1. tool_trajectory_avg_score: 턴마다 실제 tool 호출 목록이 기대와 맞으면 1, 아니면 0. 턴 수로 평균한다.
   이름과 인자가 모두 같아야 같은 호출이다. 목록을 견주는 방식은 셋이다.
   - EXACT: 두 목록이 똑같다(기본값).
   - IN_ORDER: 기대한 호출이 그 차례대로 들어 있다. 사이에 다른 호출이 끼어도 된다.
   - ANY_ORDER: 기대한 호출이 모두 들어 있다. 차례는 보지 않는다.
2. response_match_score: 기대한 답과 실제 답의 ROUGE-1 F값. 턴 수로 평균한다.
기준(criteria)을 따로 주지 않으면 1은 1.0, 2는 0.8 이상이어야 통과다.

글의 다섯 경우(A~E)를 넣으면 답 점수는 모두 1.000이다. ROUGE의 tokenizer가 한글을 지우고
숫자 18만 남기기 때문이다. 틀린 답을 낸 E가 A와 똑같이 통과한다.

실제: google-adk 1.34.1의 TrajectoryEvaluator, ResponseEvaluator(rouge-score 0.1.2, use_stemmer=True).
https://google.github.io/adk-docs/evaluate/criteria/
https://github.com/google-research/google-research/blob/master/rouge/tokenize.py
줄인 것: Porter stemmer를 쓰지 않는다. 실제 tokenizer는 4글자가 넘는 영어 낱말을 줄기로 줄인다
(degrees → degre, partly → partli). 글의 영어 문장에서는 짝이 되는 낱말이 같이 줄어 점수가 같다.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from mini_agent.evalset import EvalCase
from mini_agent.trace import ToolUse

TOOL_SCORE = "tool_trajectory_avg_score"
RESPONSE_SCORE = "response_match_score"
# 실제: ADK가 test_config.json 없이 쓰는 기본 기준.
DEFAULT_CRITERIA: dict[str, float] = {TOOL_SCORE: 1.0, RESPONSE_SCORE: 0.8}
# 실제: rouge-score의 tokenize. 소문자로 바꾼 뒤 영어 알파벳과 숫자가 아닌 글자를 모두 공백으로 바꾼다.
NON_ALNUM = re.compile(r"[^a-z0-9]+")


class Match(Enum):
    """tool 호출 목록을 견주는 방식."""

    EXACT = "EXACT"
    IN_ORDER = "IN_ORDER"
    ANY_ORDER = "ANY_ORDER"


def _key(use: ToolUse) -> tuple[str, str]:
    # 인자 dict는 해시가 안 되므로 정렬한 글자로 바꿔 비교한다. "Seoul"과 "seoul"은 다른 글자다.
    return use.name, repr(sorted(use.args.items()))


def trajectory_match(
    expected: Sequence[ToolUse], actual: Sequence[ToolUse], match: Match = Match.EXACT
) -> bool:
    """턴 하나의 tool 호출 목록이 기대와 맞는지."""
    want, got = [_key(u) for u in expected], [_key(u) for u in actual]
    if match is Match.EXACT:
        return want == got
    if match is Match.IN_ORDER:
        rest = iter(got)
        # 차례대로 찾되, 찾은 자리 뒤에서만 다음 것을 찾는다(부분 수열인지 본다).
        return all(any(k == g for g in rest) for k in want)
    return not Counter(want) - Counter(got)


def rouge_tokens(text: str) -> list[str]:
    """ROUGE가 보는 낱말. 한글은 남지 않는다."""
    return NON_ALNUM.sub(" ", text.lower()).split()


@dataclass(frozen=True)
class Rouge:
    """ROUGE-1의 세 값. precision은 실제 답 쪽, recall은 기대한 답 쪽에서 겹친 비율이다."""

    precision: float
    recall: float
    f: float


def rouge1(reference: str, candidate: str) -> Rouge:
    """기대한 답(reference)과 실제 답(candidate)의 ROUGE-1. 같은 낱말은 적게 나온 쪽 수만큼 겹친다."""
    ref, cand = Counter(rouge_tokens(reference)), Counter(rouge_tokens(candidate))
    overlap = sum((ref & cand).values())
    if overlap == 0:
        return Rouge(0.0, 0.0, 0.0)
    p, r = overlap / sum(cand.values()), overlap / sum(ref.values())
    return Rouge(p, r, 2 * p * r / (p + r))


@dataclass(frozen=True)
class CaseResult:
    """eval case 하나의 채점 결과.

    Attributes:
        tool_per_turn: 턴마다의 tool 호출 점수(0 또는 1).
        response_per_turn: 턴마다의 ROUGE-1 F값.
        passed: 두 평균이 모두 기준 이상인지.
    """

    tool_per_turn: tuple[float, ...]
    response_per_turn: tuple[float, ...]
    passed: bool

    @property
    def tool_score(self) -> float:
        """tool_trajectory_avg_score."""
        return sum(self.tool_per_turn) / len(self.tool_per_turn)

    @property
    def response_score(self) -> float:
        """response_match_score."""
        return sum(self.response_per_turn) / len(self.response_per_turn)


def score_case(
    case: EvalCase,
    actual_uses: Sequence[Sequence[ToolUse]],
    actual_answers: Sequence[str],
    match: Match = Match.EXACT,
    criteria: Mapping[str, float] = DEFAULT_CRITERIA,
) -> CaseResult:
    """턴마다의 실제 tool 호출과 답을 받아 eval case 하나를 채점한다."""
    if not len(case.conversation) == len(actual_uses) == len(actual_answers):
        raise ValueError("턴 수가 eval case와 다르다")
    tools = tuple(
        float(trajectory_match(inv.tool_uses, got, match))
        for inv, got in zip(case.conversation, actual_uses, strict=True)
    )
    answers = tuple(
        rouge1(inv.final_response, got).f
        for inv, got in zip(case.conversation, actual_answers, strict=True)
    )
    passed = (
        sum(tools) / len(tools) >= criteria[TOOL_SCORE]
        and sum(answers) / len(answers) >= criteria[RESPONSE_SCORE]
    )
    return CaseResult(tools, answers, passed)
