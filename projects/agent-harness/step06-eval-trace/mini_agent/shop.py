"""과일 값 예제의 도구: 가격표(Price, Market)와 계산기(Calculator), 그리고 질문 문장.

짝 글 「계획을 먼저 세우고 실행하면 무엇이 달라질까?」와 「Agent는 실패한 시도에서 무엇을 남길까?」가
같은 예제를 쓴다. "사과 3개와 배 2개를 사면 모두 얼마인가?" 정답은 3*1200 + 2*2500 = 8600원이다.

도구는 실제로 돌린다. 모델 쪽만 가짜다.
- Price/Market: dict를 찾는다. 품절이면 글자 "품절"을 돌려준다(예외가 아니라 관측 결과다).
- Calculator: "3*1200 + 2*2500"처럼 곱셈과 덧셈만 있는 식을 계산한다. 숫자가 아닌 것이 섞이면
  ValueError를 낸다. eval은 쓰지 않는다. 모델이 쓴 글자를 그대로 실행하면 안 되기 때문이다.

실제: ReWOO 논문의 Calculator는 LLM이나 Python 식 평가를 쓴다. 여기서는 덧셈과 곱셈만 둔다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping

# 가게 가격표(원, 한 개 값). 질문은 앞에서부터 n종을 고른다.
SHOP_PRICES: dict[str, int] = {
    "사과": 1200,
    "배": 2500,
    "귤": 500,
    "감": 900,
    "복숭아": 1800,
    "포도": 4000,
    "자두": 700,
    "키위": 800,
    "참외": 2000,
    "수박": 15000,
}
FRUITS = tuple(SHOP_PRICES)
SOLD_OUT = "품절"

# Reflexion 글: 마트는 배가 품절이고, 시장에는 배가 있다. None이 품절이다.
MART_PRICES: dict[str, int | None] = {"사과": 1200, "배": None}
MARKET_PRICES: dict[str, int | None] = {"배": 2500}

# 식에 들어갈 수 있는 글자: 숫자, +, *, 빈칸.
_EXPR_CHARS = re.compile(r"[0-9+* ]+")

Tool = Callable[[str], str]


def counts_of(n: int) -> list[int]:
    """과일 n종의 개수. 첫 과일 3개, 둘째 2개, 나머지는 1개씩(글의 규칙)."""
    return [3, 2] + [1] * (n - 2)


def question(n: int) -> str:
    """과일 n종을 사는 질문 한 줄. n=2이면 "질문: 사과 3개와 배 2개를 사면 모두 얼마인가?"."""
    parts = [f"{f} {c}개" for f, c in zip(FRUITS[:n], counts_of(n), strict=True)]
    items = f"{parts[0]}와 {parts[1]}" if n == 2 else ", ".join(parts)
    return f"질문: {items}를 사면 모두 얼마인가?\n"


def parse_items(text: str) -> list[tuple[str, int]]:
    """질문 줄에서 (과일, 개수)를 읽는다. "사과 3개와 배 2개" → [("사과", 3), ("배", 2)]."""
    return [(name, int(count)) for name, count in re.findall(r"(\S+) (\d+)개", text)]


def calculator(expr: str) -> str:
    """곱셈과 덧셈만 있는 식을 계산한다. "3*1200 + 2*2500" → "8600".

    Raises:
        ValueError: 숫자, +, *, 빈칸 밖의 글자가 있거나 식의 꼴이 아닐 때. 메시지는 식 그대로다.
    """
    if not _EXPR_CHARS.fullmatch(expr):
        raise ValueError(expr)
    total = 0
    for term in expr.split("+"):
        product = 1
        for factor in term.split("*"):
            product *= int(factor)  # 빈 칸("3**2" 등)은 int("")에서 ValueError가 난다.
        total += product
    return str(total)


def price_tool(prices: Mapping[str, int | None]) -> Tool:
    """가격표 하나를 도구로 만든다. None이면 "품절"을 돌려준다."""

    def look_up(fruit: str) -> str:
        value = prices[fruit]
        return SOLD_OUT if value is None else str(value)

    return look_up


def shop_tools(prices: Mapping[str, int | None] = SHOP_PRICES) -> dict[str, Tool]:
    """ReWOO 글의 도구 두 개: Price, Calculator."""
    return {"Price": price_tool(prices), "Calculator": calculator}


def mart_tools() -> dict[str, Tool]:
    """Reflexion 글의 도구 세 개: Price(마트), Market(시장), Calculator."""
    return {
        "Price": price_tool(MART_PRICES),
        "Market": price_tool(MARKET_PRICES),
        "Calculator": calculator,
    }
