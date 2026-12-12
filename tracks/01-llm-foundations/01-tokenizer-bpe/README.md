# 01. 토크나이저: BPE를 손으로, 라이브러리로, 실제 모델로

## 배우는 것
- BPE는 "가장 자주 붙어 나온 쌍을 하나로 합친다"를 되풀이해 vocab을 만든다는 것. 장난감 말뭉치(단어 16개)에서 merge 10번으로 vocab이 11 → 21, symbol이 95 → 28이 된다.
- 처음 보는 단어는 배운 merge를 학습 순서대로 적용해 자른다는 것. lowest → `low` + `est</w>`(id [15, 13]).
- 실제 tokenizer(GPT-2, Qwen3)는 byte 256개에서 시작하고 정규식으로 먼저 조각을 낸다는 것. 이 두 가지를 더한 우리 encoder가 Hugging Face와 같은 id를 낸다.

## 준비
- 앞 lesson: 없음. 이 track의 첫 lesson이다.
- 실행 환경: [CPU]. track README의 "돌리기"대로 환경을 만든다.
- 실제 모델 파일: GPT-2(약 0.6GB), Qwen3-0.6B(약 1.5GB). 없으면 그 테스트와 노트북 셀은 건너뛴다. 받기: `python ../real_model.py --download`

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/01-llm-foundations/01-tokenizer-bpe
python run.py                                    # 글의 말뭉치, merge 10번, lowest 자르기
python run.py --merges 4 --word lowest           # merge를 4번만 배웠다면
python run.py --text "토크나이저" --model qwen3  # 실제 tokenizer로 자르기
python -m pytest                                 # 글의 숫자를 지키는 테스트
jupyter lab walkthrough.ipynb                    # 손 → 라이브러리 → 실제 모델
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `bpe.py` `pair_counts` | 단어 빈도를 곱해 쌍을 세는 두 줄 |
| 2 | `bpe.py` `learn_bpe` | `max`로 쌍 하나를 고르고 말뭉치 전체에 합치는 반복. 동률이면 먼저 센 쌍 |
| 3 | `bpe.py` `encode_word` | 새 단어에 merge를 학습 순서대로 한 번씩 적용 |
| 4 | `byte_bpe.py` `bytes_to_unicode` | byte 256개를 눈에 보이는 글자로 바꾸는 표(공백 → `Ġ`) |
| 5 | `byte_bpe.py` `ByteBPE.from_folder` | vocab.json과 merges.txt를 읽는 곳. 첫 줄만 주석인 까닭 |
| 6 | `byte_bpe.py` `ByteBPE.bpe` | 순위가 가장 높은 쌍부터 합치는 반복 |
| 7 | `tests/test_byte_bpe.py` | Hugging Face tokenizer와 id를 맞춰 보는 테스트 |

## 바꿔 보기
1. `--merges`: 4로 줄이면 lowest는 몇 조각이 될까? 4번째 merge(l+o)까지만 배운 상태를 손으로 그려 본다.
2. `--word`: `newest`, `lowerest`, `west`를 넣어 본다. 어느 단어가 한 조각이 되고, 어느 단어가 글자 단위로 흩어질까?
3. `--model`: 같은 한국어 문장을 `gpt2`와 `qwen3`로 잘라 token 수를 비교한다. 숫자 `2026`은 어느 쪽이 더 잘게 자를까?

## 예상 결과
`python run.py`의 출력.

```
merge  고른 쌍            빈도  symbol 수  vocab 크기
    1  e + s                 9         86          12
    2  es + t                9         77          13
    3  est + </w>            9         68          14
    ...
   10  w + i                 3         28          21
'lowest' -> ['low', 'est</w>']  id [15, 13]
```

- 첫 merge에서 e+s, s+t, t+`</w>`가 모두 9로 같다. 먼저 센 e+s를 고른다.
- symbol 수는 95에서 28로, vocab은 11에서 21로 간다.
- GPT-2로 "The capital of France is"는 [464, 3139, 286, 4881, 318], '토크나이저'는 token 14개다. Qwen3는 같은 단어를 7개로 자른다.
- Qwen3-0.6B의 tokenizer는 id 151,669개를 쓰고 config의 `vocab_size`는 151,936이라 embedding 행 267개가 남는다.
- `python -m pytest`는 이 폴더의 테스트 13개가 모두 통과한다(모델 파일이 없으면 6개는 건너뛴다).

## 더 읽기
- 블로그 글: 「토크나이저는 문장을 어떻게 자를까? (BPE를 손으로 한 번)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Sennrich et al., "Neural Machine Translation of Rare Words with Subword Units", ACL 2016: https://aclanthology.org/P16-1162/
- Radford et al., "Language Models are Unsupervised Multitask Learners"(GPT-2), 2019, 2.2절 Input Representation
- GPT-2 `bytes_to_unicode`와 정규식: https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/encoder.py#L9
- Hugging Face tokenizers의 BPE 합치기(`Word::merge_all`): https://github.com/huggingface/tokenizers/blob/301277072263fb3830eb66eec7e47adadf76f1dc/tokenizers/src/models/bpe/word.rs#L162
- Qwen3-0.6B tokenizer 파일(commit c1899de): https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json
