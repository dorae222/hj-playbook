"""window 밖의 메모리 세 층: episodic(있었던 일), semantic(알게 된 사실), procedural(일하는 방법).

세션이 끝나면 목록은 버려진다. 다음 세션에서 쓰려면 세션 밖(여기서는 JSON Lines 파일)에 적어 두었다가
다음 호출의 입력에 다시 넣어야 한다. 무엇을 적고 언제 꺼내는지는 층마다 다르다.
- episodic: 턴마다 날짜와 함께 그대로 적는다. 지난 일을 묻는 호출에만 맞는 기록 하나를 꺼낸다.
- semantic: 사실이 나온 턴에서 뽑아 짧게 다시 쓴다. 짧은 목록이라 호출마다 넣는다.
- procedural: 사용자가 정한 일하는 규칙. system 메시지에 붙여 호출마다 넣는다.

실제:
- CoALA(Sumers et al., TMLR 2024)의 메모리 구분: https://arxiv.org/abs/2309.02427
  working memory는 호출마다 입력을 만드는 재료이고, 오래 두는 메모리는 episodic, semantic, procedural이다.
  procedural을 Agent가 스스로 고치는 일은 다른 둘보다 위험하다고 본다.
- LangMem Conceptual Guide(procedural memory를 system 지시로 두는 예):
  https://langchain-ai.github.io/langmem/concepts/conceptual_guide/

줄인 것: 사실과 규칙은 낱말 규칙(EXTRACT_RULES)으로 뽑는다. 실제로는 LLM 호출로 뽑으므로 적을 때마다
호출이 한 번 더 든다. 지난 일 찾기는 글자 2-gram 겹침으로 대신한다(실제: embedding vector 검색).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from mini_agent.messages import Message, system
from mini_agent.session import BASE_SYSTEM, Head
from mini_agent.tokens import TokenTable

EPISODIC, SEMANTIC, PROCEDURAL = "episodic", "semantic", "procedural"
KINDS = (EPISODIC, SEMANTIC, PROCEDURAL)

# 사용자 말에 이 낱말이 있으면 오른쪽 항목을 적는다. 글의 예제가 적은 세 항목과 같다.
EXTRACT_RULES: tuple[tuple[str, str, str], ...] = (
    ("마포구", SEMANTIC, "사는 곳: 서울 마포구"),
    ("고양이 두 마리", SEMANTIC, "반려동물: 고양이 두 마리"),
    ("두 곳만", PROCEDURAL, "가게나 상품을 추천할 때는 두 곳까지만 알려 준다."),
)
# 질문에 이 말이 있으면 지난 일을 묻는 것으로 보고 episodic에서 찾는다.
PAST_CUES = ("지난번",)
SECTION_TITLES = {
    PROCEDURAL: "[일하는 방법]",
    SEMANTIC: "[사용자에 대해 알고 있는 것]",
    EPISODIC: "[지난 일]",
}


@dataclass(frozen=True)
class MemoryItem:
    """메모리 항목 하나.

    Attributes:
        kind: episodic, semantic, procedural 가운데 하나.
        turn: 적은 턴(세션 안에서 1부터).
        date: 적은 날. episodic은 날짜가 있어야 "얼마 전"을 따질 수 있다.
        text: 입력에 넣을 글자.
    """

    kind: str
    turn: int
    date: str
    text: str


class MemoryFile:
    """메모리를 JSON Lines 파일 하나에 적는 저장소. 한 줄이 항목 하나다.

    파일은 세션이 끝나도 남는다. 다음 세션은 load()로 읽어 시작한다.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, items: Sequence[MemoryItem]) -> None:
        """항목들을 파일 끝에 붙인다. episodic은 고치지 않고 쌓기만 한다."""
        with self.path.open("a", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    def load(self) -> list[MemoryItem]:
        """파일의 항목 전부. 파일이 없으면 빈 목록(첫 세션)."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [MemoryItem(**json.loads(line)) for line in lines if line.strip()]


def items_for_turn(turn: int, date: str, user_text: str, reply: str) -> list[MemoryItem]:
    """턴 하나가 끝났을 때 적을 항목들. episodic 하나에, 뽑힌 사실과 규칙을 더한다."""
    episode = MemoryItem(EPISODIC, turn, date, f"{date} 사용자: {user_text} / 비서: {reply}")
    extracted = [
        MemoryItem(kind, turn, date, text) for cue, kind, text in EXTRACT_RULES if cue in user_text
    ]
    return [episode, *extracted]


def of_kind(items: Sequence[MemoryItem], kind: str) -> list[MemoryItem]:
    """한 층의 항목만."""
    return [i for i in items if i.kind == kind]


def bigrams(text: str) -> set[str]:
    """글자 두 개씩의 묶음. 짧은 한국어 문장끼리 겹침을 셀 때 띄어쓰기에 덜 흔들린다."""
    return {text[i : i + 2] for i in range(len(text) - 1)}


def recall_episodes(items: Sequence[MemoryItem], question: str) -> list[MemoryItem]:
    """지난 일을 묻는 질문이면 2-gram이 가장 많이 겹치는 episodic 항목 하나, 아니면 빈 목록."""
    episodes = of_kind(items, EPISODIC)
    if not episodes or not any(cue in question for cue in PAST_CUES):
        return []
    q = bigrams(question)
    return [max(episodes, key=lambda e: len(q & bigrams(e.text)))]


def system_text(items: Sequence[MemoryItem], episodes: Sequence[MemoryItem] = ()) -> str:
    """system 메시지 글자: 기본 지시, 일하는 방법, 사용자에 대해 아는 것, (있으면) 지난 일."""
    parts = [BASE_SYSTEM]
    for kind, chosen in (
        (PROCEDURAL, of_kind(items, PROCEDURAL)),
        (SEMANTIC, of_kind(items, SEMANTIC)),
    ):
        parts.append(SECTION_TITLES[kind] + "\n" + "\n".join("- " + i.text for i in chosen))
    if episodes:
        parts.append(SECTION_TITLES[EPISODIC] + "\n" + "\n".join("- " + e.text for e in episodes))
    return "\n\n".join(parts)


def layered_head(items: Sequence[MemoryItem]) -> Head:
    """메모리를 층으로 나눠 넣는 앞부분. procedural과 semantic은 늘, episodic은 지난 일을 물을 때만."""
    return lambda question: [system(system_text(items, recall_episodes(items, question)))]


def layers_used(items: Sequence[MemoryItem], question: str) -> list[str]:
    """이 질문의 입력에 들어간 층 이름. episodic이면 꺼낸 기록의 턴도 적는다."""
    used = [kind for kind in (PROCEDURAL, SEMANTIC) if of_kind(items, kind)]
    episodes = recall_episodes(items, question)
    return used + ([f"{EPISODIC} {[e.turn for e in episodes]}"] if episodes else [])


def item_tokens(items: Sequence[MemoryItem], counter: TokenTable) -> list[int]:
    """항목 글자마다의 token 수(chat template 없이 글자만)."""
    return [counter.count_text(i.text) for i in items]


def whole_transcript_head(previous: Sequence[Message]) -> Head:
    """기준: 메모리를 나누지 않고 지난 세션의 대화를 통째로 앞에 붙인다."""
    return lambda _question: [system(BASE_SYSTEM), *previous]
