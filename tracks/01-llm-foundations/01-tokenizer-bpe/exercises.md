# 01 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(`python solutions/check.py`).

## 과제 1. merge를 4번만 배웠다면
글의 말뭉치에서 merge를 4번(e+s, es+t, est+`</w>`, l+o)만 배운 상태로 lowest를 자르면 몇 조각이 되고 id는 무엇일까?
id는 vocab 안의 위치다(처음 글자 11개 뒤에 merge로 생긴 symbol이 붙는다). 손으로 먼저 풀고 `python run.py --merges 4`로 확인한다.

## 과제 2. 주석 줄을 잘못 버리면
GPT-2의 merges.txt는 첫 줄이 `#version: 0.2`다. `ByteBPE.from_folder`가 `#`으로 시작하는 줄을 **모두** 버린다면
merge 규칙이 몇 개 사라질까? 그때 `'## Title'`은 token 몇 개가 될까(원래는 2개)?

## 과제 3. 숫자를 자르는 규칙
`'2026년 12월'`을 GPT-2와 Qwen3로 자른다. 두 tokenizer의 token 수는 몇 개이고, 숫자 부분은 어떻게 잘릴까?
GPT-2 정규식의 `\p{N}+`와 Qwen 정규식의 `\p{N}`이 어떻게 다르게 작동하는지로 설명한다.
