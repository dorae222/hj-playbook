"""Reflexion: 틀린 trial에서 반성(reflection)을 적어 두고 다음 trial의 prompt에 넣는다.

Shinn et al., 「Reflexion: Language Agents with Verbal Reinforcement Learning」(NeurIPS 2023),
https://arxiv.org/abs/2303.11366 의 세 부품을 과일 값 예제로 돌린다.
- Actor: ReAct로 질문을 푼다. prompt에 memory(지난 reflection)를 넣는다.
- Evaluator: 답이 정답과 글자까지 같은지 본다(HotpotQA 실험의 exact match). 맞음/틀림 하나만 준다.
- Self-reflection: 틀린 trial의 기록을 읽고 까닭과 다음 계획을 몇 문장으로 쓴다. 이것이 episodic memory다.

memory를 prompt에 넣는 꼴은 공식 저장소(noahshinn/reflexion) hotpotqa_runs의 format_reflections,
지난 trial을 통째로 넣는 꼴은 format_last_attempt를 따랐다.

가짜 모델: mart_actor는 prompt에 "Reflections:"가 있으면 시장에서 배 값을 찾는 길을, 없으면 품절을
보고 사과 값만 답하는 길을 간다. 출력 글자는 짝 글 「Agent는 실패한 시도에서 무엇을 남길까?」의
손으로 쓴 trial과 같다. reflection도 그 글의 문장을 그대로 낸다.
줄인 것: 논문은 memory를 최근 1~3개로 자른다(Ω). 여기서는 trial이 둘이라 자를 일이 없다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from mini_agent.plan import last_question
from mini_agent.prompts import (
    ACTOR_CONTEXT,
    LAST_TRIAL_END,
    LAST_TRIAL_HEADER,
    REACT_EXEMPLAR,
    REFLECT_INSTRUCTION,
    REFLECTION_HEADER,
)
from mini_agent.shop import mart_tools, question
from mini_agent.textloop import (
    Counter,
    TextCall,
    TextRun,
    call,
    run_text_react,
    scripted,
    step_text,
)

QUESTION = question(2)  # "질문: 사과 3개와 배 2개를 사면 모두 얼마인가?\n"
ANSWER_KEY = "8600원"  # 3*1200 + 2*2500
# 논문 HotpotQA 실험의 trial 수는 더 많다. 예제는 두 번째 trial에서 맞히므로 2로 둔다.
REFLEXION_MAX_TRIALS = 2

Step = tuple[str, str, str]  # (Thought, 도구 이름, 인자)
# memory 없이 푼 trial: 배가 품절이라 사과 값만 답한다.
TRIAL1: tuple[Step, ...] = (
    ("사과 한 개 값을 알아야 한다.", "Price", "사과"),
    ("배 한 개 값을 알아야 한다.", "Price", "배"),
    ("배는 품절이라 값을 알 수 없다. 살 수 있는 사과 3개 값만 계산한다.", "Calculator", "3*1200"),
    ("모두 3600원이다.", "Finish", "3600원"),
)
# reflection을 읽고 푼 trial: 품절이면 시장 가격표를 본다.
TRIAL2: tuple[Step, ...] = (
    ("사과 한 개 값을 알아야 한다.", "Price", "사과"),
    ("배 한 개 값을 알아야 한다.", "Price", "배"),
    ("마트에 배가 품절이다. Reflection대로 시장 가격표에서 배 값을 찾는다.", "Market", "배"),
    ("사과 3개와 배 2개 값을 더한다.", "Calculator", "3*1200 + 2*2500"),
    ("모두 8600원이다.", "Finish", "8600원"),
)
REFLECTION = (
    "배가 마트에서 품절이라 사과 3개 값만 답해서 틀렸다. 질문은 배 2개를 포함한 값을 묻는다. "
    "다음에는 Price가 품절을 돌려주면 Market으로 같은 과일의 값을 찾아 더한다."
)


def outputs(steps: Sequence[Step]) -> list[str]:
    """손으로 적은 step들을 모델 출력 글자로 바꾼다."""
    return [step_text(i, th, name, arg) for i, (th, name, arg) in enumerate(steps, 1)]


def mart_actor(prompt: str) -> str:
    """Actor 가짜 모델. memory에 reflection이 있으면 TRIAL2, 없으면 TRIAL1의 다음 step을 쓴다."""
    steps = TRIAL2 if "Reflections:" in prompt else TRIAL1
    done = last_question(prompt)[1].count("Thought ")
    return outputs(steps)[done]


def evaluator(answer: str | None) -> bool:
    """정답과 글자가 같으면 맞음. "8,600원"이나 "8600"도 틀림으로 친다(exact match)."""
    return answer is not None and answer.strip() == ANSWER_KEY


def format_reflections(reflections: Sequence[str]) -> str:
    """reflection 목록을 memory 글자로. 머리말 + "Reflections:" + 한 줄에 하나씩."""
    return REFLECTION_HEADER + "Reflections:\n- " + "\n- ".join(reflections) + "\n"


def format_last_attempt(scratch: str) -> str:
    """지난 trial의 기록 전체를 memory 글자로. 머리말 + 질문 + 기록 + 끝 표시."""
    return LAST_TRIAL_HEADER + QUESTION + scratch + LAST_TRIAL_END


def actor_head(memory: str = "") -> str:
    """Actor 호출마다 맨 앞에 다시 넣는 글자. memory는 예시와 질문 사이에 들어간다."""
    return ACTOR_CONTEXT + REACT_EXEMPLAR + memory + QUESTION


def reflect_prompt(scratch: str) -> str:
    """Self-reflection 호출의 입력: 지시문 + 지난 trial(질문과 기록) + "Reflection:"."""
    return REFLECT_INSTRUCTION + "지난 trial:\n" + QUESTION + scratch + "Reflection:"


def run_trial(memory: str, count: Counter, steps: Sequence[Step] | None = None) -> TextRun:
    """trial 하나. steps를 주면 그 출력을 그대로 내는 모델을, 아니면 mart_actor를 쓴다."""
    llm = scripted(outputs(steps)) if steps is not None else mart_actor
    return run_text_react(llm, mart_tools(), actor_head(memory), count)


@dataclass
class ReflexionRun:
    """trial을 되풀이한 기록. reflections[i]는 trials[i]가 틀린 뒤 쓴 reflection 호출이다."""

    trials: list[TextRun] = field(default_factory=list)
    reflections: list[TextCall] = field(default_factory=list)
    memory: list[str] = field(default_factory=list)

    @property
    def calls(self) -> int:
        """LLM 호출 수: trial마다의 Actor 호출 + reflection 호출."""
        return sum(len(t.calls) for t in self.trials) + len(self.reflections)

    @property
    def prompt_tokens(self) -> int:
        """입력 token 합."""
        actor = sum(sum(t.prompt_tokens) for t in self.trials)
        return actor + sum(r.prompt_tokens for r in self.reflections)


def run_reflexion(count: Counter, max_trials: int = REFLEXION_MAX_TRIALS) -> ReflexionRun:
    """Actor → Evaluator → (틀리면) Self-reflection → memory에 더하고 다시 Actor."""
    run = ReflexionRun()
    for t in range(max_trials):
        memory = format_reflections(run.memory) if run.memory else ""
        trial = run_trial(memory, count)
        run.trials.append(trial)
        if evaluator(trial.answer) or t == max_trials - 1:
            break  # 맞혔거나, 다음 trial이 없어 reflection을 써도 쓸 곳이 없다.
        text, rec = call(lambda _: REFLECTION, reflect_prompt(trial.scratch), "reflect", count)
        run.reflections.append(rec)
        run.memory.append(text)
    return run


# ---- memory에 무엇을 넣나: 같은 trial 2 출력, memory만 바꾼다 ----

MEMORY_VARIANTS = ("없음", "Reflection 하나", "지난 trial 기록 전체", "기록 전체 + Reflection")


@dataclass(frozen=True)
class MemoryRow:
    """memory 하나를 넣었을 때 trial 2의 입력 token. extra는 memory 없음보다 더 읽은 양."""

    name: str
    memory_tokens: int
    trial_tokens: int
    extra: int


def memory_texts(trial1_scratch: str) -> dict[str, str]:
    """네 가지 memory 글자. 기록 전체는 trial 1의 Thought·Action·Observation이다."""
    refl, last = format_reflections([REFLECTION]), format_last_attempt(trial1_scratch)
    return dict(zip(MEMORY_VARIANTS, ("", refl, last, last + refl), strict=True))


def compare_memory(count: Counter) -> list[MemoryRow]:
    """memory 네 가지로 같은 trial 2를 돌려 입력 token을 비교한다."""
    texts = memory_texts(run_trial("", count, TRIAL1).scratch)
    sums = {name: sum(run_trial(mem, count, TRIAL2).prompt_tokens) for name, mem in texts.items()}
    base = sums[MEMORY_VARIANTS[0]]
    return [
        MemoryRow(name, count(mem) if mem else 0, sums[name], sums[name] - base)
        for name, mem in texts.items()
    ]
