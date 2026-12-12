"""pass^k와 pass@k: 같은 과제를 여러 번 돌린 성공과 실패를 하나의 점수로 모으는 두 방식.

과제 하나를 n번 돌려(trial) c번 성공했다고 하자.
- pass^k: n번 중 k번을 골랐을 때 k번 모두 성공일 확률 C(c, k) / C(n, k). 매번 해내는지를 묻는다.
- pass@k: k번 중 한 번이라도 성공일 확률 1 - C(n - c, k) / C(n, k). 맞는 답을 골라낼 test가 있을 때 쓴다.
과제마다 구해 평균한다. k = 1이면 둘이 같고, 벤치마크가 대표 점수로 내는 값이 대개 이것이다.

글 「성공률이 같은 두 agent는 똑같이 믿고 맡길 수 있을까?」의 예제: 과제 4개를 8번씩 돌린 agent 둘.
A는 과제마다 4번, B는 8, 8, 0, 0번 성공했다. 둘 다 16 / 32이고 pass^1은 0.5다.
A의 pass^k는 0.2143(k=2), 0.0714, 0.0143, 그리고 k ≥ 5에서 0이다. B는 k와 상관없이 0.5다.

실제: Yao et al., "τ-bench" (arXiv:2406.12045) 4절의 pass^k 추정식. pass@k 추정식은
Chen et al., "Evaluating Large Language Models Trained on Code" (arXiv:2107.03374)와 같다.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import comb

TRIALS = 8  # 글의 예제: 과제마다 trial 8번
AGENT_A = (4, 4, 4, 4)  # 과제마다 성공 횟수
AGENT_B = (8, 8, 0, 0)
# 실제: τ-bench 논문 Table 2, 소매 과제에서 function calling을 쓴 gpt-4o의 pass^1.
TAU_GPT4O_PASS1 = 0.612
# 실제: 같은 논문 Figure 4. gpt-4o의 pass^8은 25% 아래로 떨어진다.
TAU_GPT4O_PASS8_BELOW = 0.25


def pass_hat_k(n: int, c: int, k: int) -> float:
    """과제 하나의 pass^k. c < k면 0이다(성공한 trial이 모자라 k개를 고를 수 없다)."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"0 <= c <= n, 1 <= k <= n이어야 한다: n={n}, c={c}, k={k}")
    return comb(c, k) / comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    """과제 하나의 pass@k. 실패한 trial만 k개를 고를 확률을 1에서 뺀다."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"0 <= c <= n, 1 <= k <= n이어야 한다: n={n}, c={c}, k={k}")
    return 1 - comb(n - c, k) / comb(n, k)


def mean_pass_hat_k(successes: Sequence[int], n: int, k: int) -> float:
    """과제 여럿의 pass^k 평균."""
    return sum(pass_hat_k(n, c, k) for c in successes) / len(successes)


def mean_pass_at_k(successes: Sequence[int], n: int, k: int) -> float:
    """과제 여럿의 pass@k 평균."""
    return sum(pass_at_k(n, c, k) for c in successes) / len(successes)


def uniform_pass_k(p: float, k: int) -> float:
    """모든 과제의 성공 확률이 똑같이 p라면 pass^k는 p^k다. 실제 값과 견줄 기준선."""
    return p**k


def table(n: int = TRIALS) -> list[tuple[int, float, float, float, float]]:
    """k = 1..n의 (k, A의 pass^k, B의 pass^k, A의 pass@k, B의 pass@k)."""
    return [
        (
            k,
            mean_pass_hat_k(AGENT_A, n, k),
            mean_pass_hat_k(AGENT_B, n, k),
            mean_pass_at_k(AGENT_A, n, k),
            mean_pass_at_k(AGENT_B, n, k),
        )
        for k in range(1, n + 1)
    ]
