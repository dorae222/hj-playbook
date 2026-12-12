"""step01 과제의 답을 코드로 확인한다. 이 단계 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

import math

from mini_engine.scenarios import first_token_step, trace_single_request


def predicted_steps(prompt_len: int, max_tokens: int, budget: int) -> int:
    """과제 1의 식: prompt를 나누는 step 수 + 남은 출력 token 수."""
    return math.ceil(prompt_len / budget) + max_tokens - 1


def main() -> None:
    """과제 1과 2의 예측을 실제 step 수와 비교해 찍는다."""
    # 과제 1: P=5000, M=10, B=2048
    recs = trace_single_request(prompt_len=5000, max_tokens=10, budget=2048)
    print("과제 1: 예측", predicted_steps(5000, 10, 2048), "실제", len(recs))
    assert len(recs) == predicted_steps(5000, 10, 2048) == 12

    # 과제 2: budget 1
    recs = trace_single_request(prompt_len=5, max_tokens=3, budget=1)
    print("과제 2: step 수", len(recs), "첫 token step", first_token_step(recs))
    print("        hidden", [r.hidden_shape for r in recs])
    print("        logits", [r.logits_shape for r in recs])
    assert (len(recs), first_token_step(recs)) == (7, 5)


if __name__ == "__main__":
    main()
