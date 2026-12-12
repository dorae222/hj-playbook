# step05 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(단계 폴더에서 `python -m solutions.check`).

새 글자의 token 수가 필요하면 `MissingTokenCount`가 난다. 그때는 README의 "바꿔 보기"에 적은 순서로 기록 모드를 돌려 다시 잰다.

## 과제 1. 과일 종류를 하나씩 늘리기
글의 표는 과일 2, 3, 5, 10종만 보였다. `scale_row`로 2종부터 10종까지 모두 돌린다.
- 종류마다 ReAct와 ReWOO의 입력 token 합과 배율을 적는다. 배율이 처음 5를 넘는 것은 몇 종인가?
- 한 종 늘 때 ReAct의 입력 합이 느는 폭을 차례로 적는다. 폭이 왜 계속 커지는가? 호출 수와 호출마다의 기록 길이로 설명한다.
- ReWOO의 느는 폭은 거의 같다. 4종에서 5종으로 갈 때만 조금 큰 까닭을 과일 이름에서 찾는다.

## 과제 2. Plan-and-Execute의 호출 수
Plan-and-Execute는 계획 한 번, 단계마다 실행과 다시 보기를 부른다. 실행은 작은 ReAct agent라 한 단계에 적어도 두 번이다.
- 단계가 3, 5, 11개일 때 Plan-and-Execute의 호출 수를 구하고 ReAct(단계 + Finish 한 번)와 견준다.
- 실행 agent가 한 단계를 한 번에 끝낸다고 해도(도구 호출과 답을 한 번에) ReAct보다 많은가?
- 그래도 Plan-and-Execute를 쓰는 경우는 언제인가? 배가 품절인 예로 답한다.

## 과제 3. reflection이 쌓일 때
trial이 계속 틀리면 reflection이 하나씩 memory에 쌓인다. 같은 reflection 글이 k개(1, 2, 3) 쌓였다고 하고 trial 2(다섯 호출)를 돌린다.
- k마다 memory token과 trial 2의 입력 합을 적는다. reflection 하나가 몇 token씩 더하는가? 본문(57 token)과 차이 나는 까닭은?
- 논문은 memory를 최근 1~3개로 자른다(Ω). 자르지 않고 trial 10번을 돌리면 마지막 trial의 호출마다 memory가 몇 token인가?
- 지난 trial 기록 전체(169 token)를 넣는 것과 reflection 셋을 넣는 것을 token과 담긴 내용으로 견준다.
