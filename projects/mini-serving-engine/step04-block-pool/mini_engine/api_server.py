"""API server: 문장을 token id로 바꿔 engine core에 넘기고, 돌아온 token id를 문장으로 바꾼다.

`vllm serve`를 GPU 한 장에 띄우면 프로세스가 둘 생긴다. HTTP를 받는 API server와 step 루프를 도는 engine core다.
API server는 tokenizer로 prompt를 token id로 바꿔 engine core에 보내고, engine core가 step마다 돌려주는
token id를 모아 문장으로 바꾼다(detokenize). engine core는 문장을 보지 않는다.

짝이 되는 실제 코드: vLLM `AsyncLLM.generate`, `AsyncLLM.add_request`, OpenAI completions 처리
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/engine/async_llm.py#L769
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/entrypoints/openai/completion/serving.py

실제 vLLM의 API server는 HTTP 요청을 비동기로 받고, 요청을 ZMQ로 engine core 프로세스에 보낸다.
tokenizer는 모델과 함께 받은 BPE tokenizer다.
여기서는 함수 호출로 engine core를 직접 부르고, tokenizer는 글의 예제 문장만 아는 작은 표다.
"""

from __future__ import annotations

from dataclasses import dataclass

from mini_engine.engine_core import EngineCore
from mini_engine.request import Request

# Qwen3-0.6B tokenizer가 "The capital of France is"를 나눈 결과.
# 출처: Qwen/Qwen3-0.6B의 tokenizer.json. 단어 앞 공백은 BPE에서 "Ġ"로 붙는다.
EXAMPLE_VOCAB: dict[str, int] = {
    "The": 785,
    " capital": 6722,
    " of": 315,
    " France": 9625,
    " is": 374,
}


class ToyTokenizer:
    """글의 예제 문장만 아는 tokenizer.

    단어를 공백으로 나누고, 둘째 단어부터는 앞에 공백을 붙여 표에서 찾는다.
    표에 없는 단어나 id는 다루지 않고 "<id>" 꼴로 보여 준다.

    예:
        >>> ToyTokenizer().encode("The capital of France is")
        [785, 6722, 315, 9625, 374]
        >>> ToyTokenizer().decode([9625, 12345])
        ' France<12345>'
    """

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.vocab = dict(vocab or EXAMPLE_VOCAB)
        self.inverse = {i: w for w, i in self.vocab.items()}

    def encode(self, text: str) -> list[int]:
        """문장을 token id 목록으로 바꾼다. 표에 없는 단어가 있으면 KeyError."""
        # 실제: BPE 규칙으로 글자 조각을 합쳐 나간다. 여기서는 단어 단위 표 하나로 대신한다.
        words = text.split(" ")
        pieces = [words[0]] + [" " + w for w in words[1:]]
        return [self.vocab[p] for p in pieces]

    def decode(self, token_ids: list[int]) -> str:
        """token id 목록을 문장으로 바꾼다. 표에 없는 id는 "<id>"로 쓴다."""
        return "".join(self.inverse.get(t, f"<{t}>") for t in token_ids)


@dataclass
class Completion:
    """요청 하나의 결과.

    Attributes:
        prompt_token_ids: prompt를 tokenize한 결과.
        output_token_ids: engine core가 돌려준 출력 token id.
        text: 출력 token을 문장으로 바꾼 것.
        num_steps: 이 요청이 끝날 때까지 돈 step 수.
    """

    prompt_token_ids: list[int]
    output_token_ids: list[int]
    text: str
    num_steps: int


class ApiServer:
    """tokenizer와 engine core를 잇는 API server.

    Args:
        engine_core: 요청을 돌릴 engine core.
        tokenizer: 문장과 token id를 오가는 tokenizer.

    예:
        >>> server = ApiServer(EngineCore())
        >>> c = server.generate("The capital of France is", max_tokens=3)
        >>> c.prompt_token_ids, len(c.output_token_ids), c.num_steps
        ([785, 6722, 315, 9625, 374], 3, 3)
    """

    def __init__(self, engine_core: EngineCore, tokenizer: ToyTokenizer | None = None) -> None:
        self.engine_core = engine_core
        self.tokenizer = tokenizer or ToyTokenizer()
        self._next_id = 0

    def generate(self, prompt: str, max_tokens: int) -> Completion:
        """문장 하나를 받아 출력 token을 max_tokens개 만들 때까지 engine core를 돌린다."""
        # 1) tokenize: engine core에는 문장이 아니라 token id만 넘어간다.
        prompt_ids = self.tokenizer.encode(prompt)
        req_id = f"req-{self._next_id}"
        self._next_id += 1
        # 2) engine core에 요청을 넣는다.
        # 실제: AsyncLLM.add_request가 ZMQ로 engine core 프로세스에 보낸다.
        self.engine_core.add_request(Request(req_id, prompt_ids, max_tokens))
        output_ids: list[int] = []
        num_steps = 0
        # 3) engine core가 step마다 돌려주는 token id를 모은다.
        # 실제: engine core는 따로 루프를 돌고, API server는 출력이 오기를 기다렸다가 받는다.
        while True:
            outputs = self.engine_core.step()
            num_steps += 1
            mine = [o for o in outputs if o.request_id == req_id]
            if mine:
                output_ids.extend(mine[0].new_token_ids)
                if mine[0].finished:
                    break
        # 4) detokenize: token id를 문장으로 바꾸는 일은 API server 쪽에서 한다.
        return Completion(prompt_ids, output_ids, self.tokenizer.decode(output_ids), num_steps)
