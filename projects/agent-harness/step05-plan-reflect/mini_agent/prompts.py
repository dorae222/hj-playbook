"""step05의 prompt 문구. 모델에 넣는 글자이므로 한 글자만 바뀌어도 token 수가 바뀐다.

문구는 짝 글 두 편의 예제와 같다. 테스트가 그 글의 token 수를 지키므로 고치지 않는다.
- 「계획을 먼저 세우고 실행하면 무엇이 달라질까? (Plan-and-Solve와 ReWOO)」: ReAct·Planner·Solver 문구
- 「Agent는 실패한 시도에서 무엇을 남길까? (Reflexion)」: Actor·Reflection·memory 문구

문구의 모양은 논문의 prompt를 한국어로 옮겨 줄인 것이다.
- ReAct(Yao et al., 2022, https://arxiv.org/abs/2210.03629): 지시문 + few-shot 예시 + 질문 +
  Thought/Action/Observation 기록. 논문의 HotpotQA prompt는 예시가 여섯 개인데 여기서는 하나다.
- ReWOO(Xu et al., 2023, https://arxiv.org/abs/2305.18323): Planner가 "Plan: … #E1 = Tool[인자]" 줄을 쓰고
  Solver가 계획과 증거(evidence)를 받아 답한다. 논문 저장소의 prompt는 영어이고 예시가 더 길다.
- Reflexion(Shinn et al., 2023, https://arxiv.org/abs/2303.11366): 공식 저장소(noahshinn/reflexion)
  hotpotqa_runs의 format_reflections와 format_last_attempt 꼴을 따랐다. 머리말은 한국어로 옮겼다.
"""

from __future__ import annotations

# ---- 도구 설명 두 벌 ----
# ReWOO 글: 가게 가격표 하나. Reflexion 글: 마트(배가 품절)와 시장 두 곳.
SHOP_TOOLS_DESC = (
    "쓸 수 있는 도구:\n"
    "Price[과일 이름]: 가게 가격표에서 그 과일 한 개의 값(원)을 돌려준다.\n"
    "Calculator[식]: 덧셈과 곱셈으로 된 식을 계산한다.\n"
)
MART_TOOLS_DESC = (
    "쓸 수 있는 도구:\n"
    "Price[과일 이름]: 마트 가격표에서 그 과일 한 개의 값(원)을 돌려준다.\n"
    "Market[과일 이름]: 시장 가격표에서 그 과일 한 개의 값(원)을 돌려준다.\n"
    "Calculator[식]: 덧셈과 곱셈으로 된 식을 계산한다.\n"
)

# ---- ReAct ----
REACT_INSTRUCTION = (
    "질문에 답하라. Thought로 생각하고 Action으로 도구를 하나 호출한다. "
    "Observation을 읽고 다음 Thought를 쓴다. 답을 알면 Finish[답]을 쓴다.\n"
)
# few-shot 예시 하나. 연필과 공책은 실제 질문(과일)과 겹치지 않게 고른 물건이다.
REACT_EXEMPLAR = (
    "예시)\n질문: 연필 2자루와 공책 1권을 사면 모두 얼마인가?\n"
    "Thought 1: 연필 한 자루 값을 알아야 한다.\nAction 1: Price[연필]\nObservation 1: 800\n"
    "Thought 2: 공책 한 권 값을 알아야 한다.\nAction 2: Price[공책]\nObservation 2: 1500\n"
    "Thought 3: 연필 2자루와 공책 1권 값을 더한다.\nAction 3: Calculator[2*800 + 1*1500]\n"
    "Observation 3: 3100\n"
    "Thought 4: 모두 3100원이다.\nAction 4: Finish[3100원]\n"
)
REACT_CONTEXT = REACT_INSTRUCTION + SHOP_TOOLS_DESC
ACTOR_CONTEXT = REACT_INSTRUCTION + MART_TOOLS_DESC

# ---- ReWOO ----
PLANNER_CONTEXT = (
    "질문을 풀 계획을 단계별로 세워라. 단계마다 Plan 한 줄과 도구 호출 하나를 #E 변수에 담는다. "
    "앞 단계의 결과는 #E1, #E2처럼 변수 이름으로 가리킨다. 도구를 실행하지 말고 계획만 쓴다.\n"
    + SHOP_TOOLS_DESC
)
PLANNER_EXEMPLAR = (
    "예시)\n질문: 연필 2자루와 공책 1권을 사면 모두 얼마인가?\n"
    "Plan: 연필 한 자루 값을 찾는다. #E1 = Price[연필]\n"
    "Plan: 공책 한 권 값을 찾는다. #E2 = Price[공책]\n"
    "Plan: 연필 2자루와 공책 1권 값을 더한다. #E3 = Calculator[2*#E1 + 1*#E2]\n"
)
# Solver에는 예시가 없다. 계획과 증거만 보고 답을 쓴다.
SOLVER_CONTEXT = (
    "아래 계획과 각 단계의 증거를 보고 질문에 답하라. 증거가 틀렸을 수 있으니 조심해서 쓴다.\n"
)

# ---- Reflexion ----
REFLECT_INSTRUCTION = (
    "너는 지난 trial에서 질문에 답하지 못했다. 답이 틀렸거나 정해진 step을 다 썼다. "
    "몇 문장으로 실패한 까닭을 진단하고, 같은 실패를 피할 새 계획을 간결하게 써라.\n"
)
REFLECTION_HEADER = (
    "이 질문에 답하려다 실패한 적이 있다. 아래 Reflection은 같은 방식으로 실패하지 않을 계획이다. "
    "이를 써서 답하는 방법을 고쳐라.\n"
)
LAST_TRIAL_HEADER = "이 질문에 답하려다 실패한 적이 있다. 아래는 지난 trial의 기록이다.\n"
LAST_TRIAL_END = "(지난 trial 끝)\n"
