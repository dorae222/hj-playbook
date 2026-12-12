# lesson 05 과제

답은 `solutions/answers.md`에 있고, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. 다섯 token을 똑같이 내는 draft
target 분포 p는 글과 같이 두고(맑다 0.40, 흐리다 0.25, 춥다 0.20, 덥다 0.10, 좋다 0.05), draft 분포 q를 다섯 token 모두 0.2로 바꾼다.
- α = Σ min(p, q)는 얼마일까? 글의 draft(α 0.70)보다 클까, 작을까?
- token별 수락 확률과 거절 뒤 분포 p'를 구한다. 어느 token이 거절되고, 거절되면 무엇으로 바뀔까?

`accept_rule(P, np.full(5, 0.2))`로 확인한다.

## 과제 2. 위치마다 α가 같다는 가정
`expected_tokens(α, γ)`는 draft 하나하나가 서로 상관없이 확률 α로 맞는다고 가정한다. GPU 기록(`logs/l05-ngram.*.metrics.txt`)의 카운터로 이 가정을 시험한다.
- 두 prompt(copy, free)의 acceptance rate를 α로 넣고 γ = 3의 기대 token 수를 구한다. 실제 mean acceptance length와 견준다.
- copy의 위치별 수락 수(189, 177, 168)로 "앞 위치가 맞았을 때 다음 위치가 맞을 비율"을 구한다. 첫 위치의 비율과 같을까? n-gram draft의 성질로 차이를 설명한다.

## 과제 3. n-gram 길이와 draft 길이
글의 JSON 예제를 다른 설정으로 따라간다.
- GPU 기록과 같은 n-gram 2~4, K 3이면 target 호출은 몇 번이고 draft는 몇 개 중 몇 개가 받아들여질까? 글의 n-gram 1~2보다 호출이 늘거나 주는 까닭을 호출 표로 설명한다.
- n-gram 1~2에서 K를 5로 늘리면 어떻게 될까?

`uv run python run.py --min-n 2 --max-n 4`, `uv run python run.py --k 5`로 호출 표를 본다.

## 과제 4. TPOT로 본 속도와 mean acceptance length
`logs/l05-base.jsonl`과 `logs/l05-ngram.jsonl`에서 두 prompt의 TPOT 중앙값을 구한다.
- n-gram을 켜면 TPOT가 몇 배 짧아질까? mean acceptance length(3.24, 1.80)와 견준다.
- 확인 한 번의 시간 = TPOT × mean acceptance length로 어림하고, n-gram을 끈 서버의 step 하나(= TPOT)와 견준다. 확인 한 번은 몇 배 길까?
- 켠 서버의 KV cache는 몇 block일까(`logs/l05-ngram.server-excerpt.log`)? 끈 서버와 견주어 무엇을 내주었는지 적는다.
