"""speculative decoding의 세 부분: draft를 받아들이는 규칙, 기대 token 수와 속도, n-gram draft.

싼 방법으로 다음 token 몇 개(draft)를 먼저 써 두고, target model이 forward 한 번으로 그것을
한꺼번에 확인한다. 처음 틀린 위치에서는 target이 자기 token을 내고 그 뒤 draft는 버린다.
그래서 target 호출 한 번에 token이 최소 1개, 최대 γ + 1개 확정된다.

짝이 되는 실제 코드와 출처
- Leviathan 외, "Fast Inference from Transformers via Speculative Decoding"(ICML 2023).
  Algorithm 1(수락 규칙), 식 (1)(기대 token 수), Table 1(c = 0일 때의 속도와 연산량).
- vLLM v0.34.0 n-gram draft(GPU kernel): vllm/v1/worker/gpu/spec_decode/ngram/speculator.py
  https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py
- vLLM spec decode 지표(num_drafts, num_draft_tokens, num_accepted_tokens):
  https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/spec_decode/metrics.py
- vLLM 문서, N-Gram과 Acceptance Metrics:
  https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/speculative_decoding/n_gram.md

실제와 다르게 줄인 것
- 실제: vLLM은 GPU kernel이 모든 (n, 위치)를 한꺼번에 맞춰 보고, (n, 위치)를 한 수로 묶은 값의
  최댓값으로 가장 긴 n, 그중 가장 오른쪽 위치를 고른다. 여기서는 긴 n부터 차례로 훑는다.
  고르는 결과는 같다.
- 실제: vLLM은 n-gram이 맞지 않으면 draft 자리를 마지막 token으로 채워 확인에 넣고 그것도
  num_drafts로 센다. prompt lookup 예제는 글처럼 "초안 없음"을 0/0으로 센다.
- 실제: target의 출력은 모델이 낸다. 여기서는 미리 정한 greedy 출력으로 흉내 낸다.
- token은 단어와 기호 하나씩으로 자른다(실제 tokenizer와 다르다).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- 1. 수락 규칙


@dataclass(frozen=True)
class AcceptRule:
    """draft 분포 q와 target 분포 p로 만든 수락 규칙.

    Attributes:
        accept: token별 수락 확률 min(1, p/q).
        alpha: q에서 뽑은 token이 수락될 확률 = Σ min(p, q).
        residual: 거절됐을 때 다시 뽑는 분포 p' = max(0, p - q) / Σ max(0, p - q).
    """

    accept: np.ndarray
    alpha: float
    residual: np.ndarray


def accept_rule(p: np.ndarray, q: np.ndarray) -> AcceptRule:
    """수락 확률, α, 거절 뒤 분포를 계산한다.

    불변식: 수락 경로 q·accept와 거절 경로 (1-α)·residual을 더하면 p와 같다.
    예) 글의 5 token 분포 -> alpha 0.70, residual [0.667, 0, 0.333, 0, 0]
    """
    accept = np.minimum(1.0, p / q)
    over = np.maximum(0.0, p - q)
    # 1 - α와 Σ max(0, p - q)는 같다(둘 다 p와 q가 겹치지 않는 넓이).
    return AcceptRule(accept, float(np.minimum(p, q).sum()), over / over.sum())


def sample_once(p: np.ndarray, q: np.ndarray, rng: np.random.Generator) -> tuple[int, bool]:
    """draft에서 하나 뽑아 수락 규칙을 거친 token과 수락 여부를 돌려준다."""
    rule = accept_rule(p, q)
    x = int(rng.choice(len(q), p=q))
    if rng.random() < rule.accept[x]:
        return x, True
    return int(rng.choice(len(p), p=rule.residual)), False


def empirical(p: np.ndarray, q: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, float]:
    """n번 뽑은 빈도와 수락 비율. 빈도는 p에, 수락 비율은 α에 가까워야 한다.

    sample_once를 n번 부르는 것과 같은 일을 배열로 한 번에 한다(20만 번도 1초 안에 끝난다).
    """
    rng = np.random.default_rng(seed)
    rule = accept_rule(p, q)
    x = rng.choice(len(q), size=n, p=q)  # draft가 뽑은 token, shape (n,)
    ok = rng.random(n) < rule.accept[x]  # 수락 여부, shape (n,)
    redraw = rng.choice(len(p), size=n, p=rule.residual)  # 거절됐을 때 쓸 token
    final = np.where(ok, x, redraw)
    return np.bincount(final, minlength=len(p)) / n, float(ok.mean())


# ---------------------------------------------------------------- 2. 기대 token 수와 속도


def expected_tokens(alpha: float, gamma: int) -> float:
    """target 호출 한 번에 확정되는 token 수의 기댓값 = (1 - α^(γ+1)) / (1 - α).

    1 + α + ... + α^γ 의 합이다. γ를 키워도 1/(1 - α)를 넘지 못한다.
    예) expected_tokens(0.8, 4) -> 3.36
    """
    if alpha == 1.0:
        return float(gamma + 1)
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def speedup(alpha: float, gamma: int, c: float) -> float:
    """속도 향상 배수 = 기대 token 수 / (γc + 1). c는 draft 한 번 / target 한 번의 실행 시간 비."""
    return expected_tokens(alpha, gamma) / (gamma * c + 1)


def ops_factor(alpha: float, gamma: int, c_hat: float = 0.0) -> float:
    """원래 AR 생성 대비 연산량 배수 = (1-α)(γĉ + γ + 1) / (1 - α^(γ+1)). 논문 Table 1은 ĉ = 0.

    target은 γ+1 위치를 계산하지만 거절된 위치는 버리므로 연산량은 늘어난다.
    """
    return (1 - alpha) * (gamma * c_hat + gamma + 1) / (1 - alpha ** (gamma + 1))


def best_gamma(alpha: float, c: float, max_gamma: int = 32) -> int:
    """speedup이 가장 큰 γ(1..max_gamma). 예) best_gamma(0.8, 0.1) -> 6"""
    return max(range(1, max_gamma + 1), key=lambda g: speedup(alpha, g, c))


# ---------------------------------------------------------------- 3. n-gram draft와 greedy 검증


@dataclass(frozen=True)
class Draft:
    """n-gram으로 찾은 draft. n이 0이면 찾지 못했다. pos는 맞은 조각의 시작 위치다."""

    n: int
    pos: int
    tokens: tuple[str, ...]


def ngram_draft(
    context: list[str], min_n: int, max_n: int, k: int, rightmost: bool = True
) -> Draft:
    """context의 끝 n token과 같은 조각을 앞에서 찾아 그 뒤 k token을 draft로 낸다.

    Args:
        context: prompt와 지금까지 생성한 token.
        min_n, max_n: 찾을 n-gram 길이의 범위(prompt_lookup_min, prompt_lookup_max).
        k: draft 길이(num_speculative_tokens). 조각 뒤 token이 모자라면 있는 만큼만 낸다.
        rightmost: 여러 곳이 맞으면 가장 오른쪽(vLLM). False면 가장 왼쪽(Transformers).

    Returns:
        Draft. 긴 n부터 찾고, 끝의 조각 자신은 찾는 범위에서 뺀다.
    """
    for n in range(min(max_n, len(context) - 1), min_n - 1, -1):
        tail = context[-n:]
        # 시작 위치 i는 끝 조각 자신(len - n)보다 앞이어야 한다.
        hits = [i for i in range(len(context) - n) if context[i : i + n] == tail]
        if hits:
            pos = hits[-1] if rightmost else hits[0]
            return Draft(n, pos, tuple(context[pos + n : pos + n + k]))
    return Draft(0, -1, ())


def verify_greedy(draft: tuple[str, ...], target: list[str]) -> tuple[int, list[str]]:
    """target의 greedy 출력과 draft를 앞에서부터 맞춰 본다.

    Args:
        draft: draft token.
        target: 지금 위치부터 target이 낼 token(len(draft) + 1개 이상 있으면 끝까지 맞춰 볼 수 있다).

    Returns:
        (받아들인 draft 수, 이번 호출에 확정된 token). 처음 틀린 곳은 target의 token으로 바뀌고,
        다 맞으면 target이 다음 token 하나를 덤으로 낸다.
    """
    accepted = 0
    for d, t in zip(draft, target, strict=False):
        if d != t:
            break
        accepted += 1
    # 받아들인 draft + target이 직접 낸 token 하나. target이 끝났으면 덤이 없다.
    return accepted, target[: accepted + 1]


@dataclass
class Call:
    """target 호출 한 번의 기록."""

    draft: Draft
    accepted: int
    emitted: list[str]


def prompt_lookup(
    prompt: list[str], target: list[str], min_n: int, max_n: int, k: int, rightmost: bool = True
) -> list[Call]:
    """target의 greedy 출력이 정해져 있을 때 prompt lookup으로 생성을 따라간다.

    예) 글의 JSON 예제(n 1~2, K 3) -> 호출 5번에 token 10개, draft 9개 중 5개 수락
    """
    calls: list[Call] = []
    out: list[str] = []
    while len(out) < len(target):
        d = ngram_draft(prompt + out, min_n, max_n, k, rightmost)
        accepted, emitted = verify_greedy(d.tokens, target[len(out) :])
        calls.append(Call(d, accepted, emitted))
        out += emitted
    return calls


# ---------------------------------------------------------------- 4. vLLM이 세는 지표


@dataclass
class SpecStats:
    """vLLM의 spec decode 카운터. /metrics의 vllm:spec_decode_num_drafts_total 등과 같은 값이다.

    Attributes:
        num_drafts: target이 draft를 확인한 횟수.
        num_draft_tokens: 낸 draft token 수.
        num_accepted_tokens: 받아들인 draft token 수.
        per_position: draft 위치별로 받아들인 횟수.
    """

    num_drafts: int = 0
    num_draft_tokens: int = 0
    num_accepted_tokens: int = 0
    per_position: list[int] = field(default_factory=list)

    def observe(self, num_draft: int, num_accepted: int) -> None:
        """확인 한 번을 더한다. 받아들인 draft는 앞에서부터 이어진 것이다."""
        self.num_drafts += 1
        self.num_draft_tokens += num_draft
        self.num_accepted_tokens += num_accepted
        if len(self.per_position) < num_draft:
            self.per_position += [0] * (num_draft - len(self.per_position))
        for i in range(num_accepted):
            self.per_position[i] += 1

    @property
    def acceptance_rate(self) -> float:
        """받아들인 draft / 낸 draft."""
        return self.num_accepted_tokens / self.num_draft_tokens

    @property
    def mean_acceptance_length(self) -> float:
        """확인 한 번에 나오는 token 수의 평균 = 1 + 받아들인 draft / 확인 횟수."""
        return 1 + self.num_accepted_tokens / self.num_drafts

    def target_forwards(self) -> int:
        """target forward 수 = prefill 1 + 확인 횟수."""
        return 1 + self.num_drafts


def stats_from_histogram(hist: list[int], k: int) -> SpecStats:
    """받아들인 draft 수의 히스토그램(0개, 1개, ..., k개인 확인 횟수)으로 SpecStats를 만든다.

    예) 글의 둘째 요청 [34, 1, 0, 3], k 3 -> 확인 38번, draft 114, 받아들인 10
    """
    s = SpecStats()
    for accepted, count in enumerate(hist):
        for _ in range(count):
            s.observe(k, accepted)
    return s


# vLLM v0.34.0 vllm/v1/spec_decode/metrics.py가 /metrics에 내는 카운터 이름.
_COUNTER_FIELDS = {
    "vllm:spec_decode_num_drafts_total": "num_drafts",
    "vllm:spec_decode_num_draft_tokens_total": "num_draft_tokens",
    "vllm:spec_decode_num_accepted_tokens_total": "num_accepted_tokens",
}
_PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
_POSITION = re.compile(r'position="(\d+)"')


def stats_from_metrics(text: str) -> SpecStats:
    """/metrics 본문(Prometheus text format)에서 spec decode 카운터를 읽는다.

    Args:
        text: `curl /metrics`의 출력. `# HELP`, `# TYPE` 줄과 `_created` gauge는 건너뛴다.

    Returns:
        서버를 띄운 뒤 쌓인 값. 요청 몇 개만의 값은 앞뒤 두 번 읽어 stats_delta로 뺀다.
    예) 'vllm:spec_decode_num_drafts_total{engine="0"} 238.0' -> num_drafts 238
    """
    s = SpecStats()
    per_pos: dict[int, int] = {}
    for line in text.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, value = line.rsplit(" ", 1)
        base = name.split("{", 1)[0]
        if base in _COUNTER_FIELDS:
            # 카운터는 float로 찍히지만(238.0) 세는 값이라 정수다.
            setattr(s, _COUNTER_FIELDS[base], int(float(value)))
        elif base == _PER_POS:
            per_pos[int(_POSITION.search(name).group(1))] = int(float(value))
    s.per_position = [per_pos[i] for i in sorted(per_pos)]
    return s


def stats_delta(after: SpecStats, before: SpecStats) -> SpecStats:
    """두 시점의 카운터 차이. 카운터는 줄지 않으므로 뺀 값이 그 사이 요청들의 몫이다."""
    before_pos = before.per_position + [0] * (len(after.per_position) - len(before.per_position))
    return SpecStats(
        after.num_drafts - before.num_drafts,
        after.num_draft_tokens - before.num_draft_tokens,
        after.num_accepted_tokens - before.num_accepted_tokens,
        [a - b for a, b in zip(after.per_position, before_pos, strict=True)],
    )
