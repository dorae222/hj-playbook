# 02. Embedding: token id가 벡터가 되는 곳, 그 벡터가 파일에 놓인 자리

## 배우는 것
- token id는 Embedding 행렬의 행 번호이고, 행 꺼내기는 one-hot × 행렬과 같다는 것. 그래서 backward에서 gradient는 입력에 나온 행에만 쌓인다.
- 가까움은 행의 값에서 생긴다는 것. 장난감 예제에서 고양이-강아지 cosine 0.980, GPT-2에서 ␣cat-␣dog 0.550(무작위 기준선 0.204).
- safetensors 파일은 `8 byte 길이 + JSON header + byte buffer`이고, header만 읽어도 모델의 뼈대가 보인다는 것. Qwen3-0.6B에서 행 하나를 byte 위치로 바로 읽는다.
- config로 센 parameter(596,049,920)와 파일에 든 값(751,632,384)이 Embedding 하나만큼 다른 까닭(`lm_head.weight` 사본)과, tokenizer가 쓰지 않는 마지막 267행.

## 준비
- 앞 lesson: 01(token id가 어디서 오는지).
- 실행 환경: [CPU]. 메모리 약 3GB(Qwen3 Embedding 행렬을 float32로 한 번 읽는다).
- 실제 모델 파일: Qwen3-0.6B, GPT-2. 없으면 그 테스트와 노트북 셀은 건너뛴다. 받기: `python ../real_model.py --download`

## 돌리기
```bash
cd tracks/01-llm-foundations/02-embedding
python run.py                                     # 꺼내기, cosine, gradient(글의 예제)
python run.py --ids 2 2 2                         # 같은 id가 세 번이면 gradient는?
python run.py --model qwen3 --token-id 151645     # <|im_end|> 행이 파일 어디에 있나
python -m pytest                                  # 글의 숫자를 지키는 테스트
jupyter lab walkthrough.ipynb
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `embedding.py` `lookup`, `one_hot` | 꺼내기가 인덱싱 한 줄이고 one-hot 곱과 같다는 것 |
| 2 | `embedding.py` `embedding_grad` | `np.add.at`을 쓰는 까닭(같은 id가 여러 번 나올 때) |
| 3 | `safetensors_reader.py` `read_header` | 8 byte를 u64로 읽고, 그 길이만큼 JSON을 읽는 두 줄 |
| 4 | `safetensors_reader.py` `TensorInfo.row_bytes`, `read_rows` | 행 i의 위치 = start + i × 행 byte |
| 5 | `safetensors_reader.py` `bf16_to_f32` | bf16이 float32의 위 16 bit라는 것 |
| 6 | `safetensors_reader.py` `write_f32` | 라이브러리와 byte까지 같게 쓰는 세 가지(이름 순, 공백 없는 JSON, 8의 배수) |
| 7 | `safetensors_reader.py` `qwen3_param_count` | config 숫자만으로 parameter를 세는 식 |

## 바꿔 보기
1. `--ids`: `2 2 2`를 넣으면 고양이 행의 gradient는 무엇일까? `grad[ids] += g`로 짰다면 어떻게 틀릴까?
2. `--token-id`: `151935`(마지막 행)와 `0`을 읽어 보고, 두 행이 파일에서 몇 byte 떨어져 있는지 먼저 계산해 본다.
3. `--model gpt2 --token-id 3797`: GPT-2 header 길이는 8의 배수일까? wte가 시작하는 byte는 4의 배수일까?

## 예상 결과
`python run.py`의 출력 일부.

```
입력 id [2, 0, 2] -> ['고양이', '강아지', '고양이']
cosine(행: 강아지, 자동차, 고양이, 트럭)
 [[1.    0.144 0.98  0.158]
 ...
gradient
 [[ 0.2  0.1 -0.1  0. ]
 [ 0.   0.   0.   0. ]
 [-0.2 -0.1  0.2  0.4]
 [ 0.   0.   0.   0. ]]
lr 0.5로 한 step 뒤 바뀌는 행: ['강아지', '고양이']
```

- 장난감 safetensors 파일은 432 byte, N = 280, id 2 행은 320~335 byte(`33 33 33 3f …`)이고 라이브러리 파일과 byte까지 같다.
- Qwen3-0.6B: header 35,552 byte, tensor 311개 모두 BF16, 값 751,632,384개. config로 세면 596,049,920개이고 차이는 Embedding 하나(155,582,464)다.
- `lm_head.weight`는 `embed_tokens.weight`와 byte까지 같다. 마지막 267행은 tokenizer가 꺼내지 않는다.
- `python -m pytest`는 테스트 12개가 모두 통과한다(모델 파일이 없으면 4개는 건너뛴다).

## 더 읽기
- 블로그 글: 「token id는 어떻게 벡터가 될까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- 블로그 글: 「HuggingFace에서 받은 모델 폴더에는 무엇이 들어 있을까? (config.json, tokenizer.json, safetensors)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Bengio et al., "A Neural Probabilistic Language Model", JMLR 3, 2003: https://www.jmlr.org/papers/v3/bengio03a.html
- Press & Wolf, "Using the Output Embedding to Improve Language Models", EACL 2017(입력·출력 행렬 공유): https://aclanthology.org/E17-2025/
- safetensors 형식: https://github.com/huggingface/safetensors (README "Format" 절)
- Qwen3의 `embed_tokens`와 `lm_head`: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L339
- Qwen3-0.6B 파일 목록(commit c1899de): https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca
