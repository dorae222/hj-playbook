# 02 과제

답은 `solutions/answers.md`에, 확인하는 코드는 `solutions/check.py`에 있다(`python solutions/check.py`).

## 과제 1. 같은 id가 세 번
입력이 [고양이, 고양이, 고양이]이고 위치마다 gradient가 [1, 1, 1, 1]이면 고양이 행의 gradient는 무엇일까?
`embedding_grad`의 `np.add.at`을 `grad[ids] += grad_out`으로 바꾸면 값이 어떻게 달라지고, 왜 그럴까?

## 과제 2. 행 길이로 쓰이지 않는 행을 찾을 수 있을까
Qwen3-0.6B에서 tokenizer가 꺼내지 않는 마지막 267행은 길이가 0.302~0.361이다.
"남는 행 중 가장 긴 행(0.3614)보다 짧거나 같은 행"을 모두 고르면 267행만 나올까? 아니라면 어떤 행이 섞이고, 그 까닭은 무엇일까?

## 과제 3. 8의 배수가 아닌 header
GPT-2의 `model.safetensors` header 길이와 `wte.weight`가 시작하는 byte를 구한다. 각각 8과 4의 배수일까?
그렇지 않다면 이 lesson의 reader가 여전히 맞게 읽는 까닭은 무엇일까?
