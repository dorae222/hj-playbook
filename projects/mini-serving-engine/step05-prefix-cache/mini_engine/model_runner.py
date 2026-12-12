"""model runner: scheduler가 정한 token들을 한 줄로 모아 모델을 돌리고 다음 token을 고른다.

step 하나에서 model runner가 하는 일은 넷이다.

1. 요청 정보 갱신: 처음 보는 요청은 prompt token id로 등록하고, 아는 요청은 계산을 마친 token 수만 맞춘다.
2. 입력 만들기: 요청마다 이번에 계산할 위치의 token id와 위치 번호를 이어 붙인다.
   요청 둘이 5개, 1개를 받았으면 모델 입력은 6행이다.
3. 모델 돌리기: hidden states (입력 행 수, 1024)를 얻는다. 이때 위치마다 Key·Value가 KV cache에 적힌다.
   KV cache는 block 단위로 나뉜 배열 하나다. 위치 p의 Key·Value는
   slot = block_ids[p // block_size] * block_size + p % block_size 칸에 적는다.
4. sample: prompt를 끝까지 계산한 요청마다 마지막 위치 한 행만 골라 logits (1, 151936)를 만들고
   가장 큰 값의 id를 고른다.

짝이 되는 실제 코드: vLLM `GPUModelRunner.execute_model`, `GPUModelRunner.sample_tokens`
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/worker/gpu/model_runner.py#L1873
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/worker/gpu/model_runner.py#L2305

실제 vLLM은 모든 요청의 token을 한 번의 forward로 계산하고, attention metadata로 요청끼리 섞이지 않게 한다.
attention kernel이 block table을 보고 block에서 바로 Key·Value를 읽으며, layer마다 KV cache가 따로 있다.
여기서는 요청마다 따로 forward를 부르고, block에서 Key·Value를 모아(gather) 연속 배열로 넘기며,
layer 두 개의 Key·Value를 열로 이어 붙인 KV cache 배열 하나만 둔다. sample은 가장 큰 값을 고른다.

앞 단계(step04)부터 prefix cache hit한 요청은 앞 block 몇 개를 다른 요청과 함께 쓴다. 그 block에는 같은
token의 Key·Value가 이미 적혀 있으므로, 이 요청은 hit한 token 수(num_computed_tokens)의 다음 위치부터
자기 block에 적는다.

이 단계(step05)에서는 가짜 모델이 layer 두 개가 되어 위치 하나의 Key·Value 폭이 16에서 32로 늘었다
(앞 16열 layer 0, 뒤 16열 layer 1). layer 1의 Key·Value는 앞 token에 따라 달라지므로, 앞이 다른 요청의
block을 잘못 가져다 쓰면 그 차이가 KV cache에 그대로 보인다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mini_engine.fake_model import FAKE_KV_DIM, FakeModel, NullModel
from mini_engine.scheduler import SchedulerOutput

# KV cache 배열의 첫 축. 0은 Key, 1은 Value다. 실제 vLLM FlashAttention backend의 배치와 같다.
KEY, VALUE = 0, 1


@dataclass
class CachedRequestState:
    """model runner가 요청마다 기억하는 값.

    Attributes:
        token_ids: 이 요청의 token id. prompt로 시작하고, 자기가 sample한 token을 뒤에 붙여 간다.
        num_computed_tokens: KV cache에 적은 위치 수.
        block_ids: 이 요청의 block table. 앞 block부터 위치 0, block_size, 2*block_size, ...에서 시작한다.
    """

    token_ids: list[int]
    num_computed_tokens: int = 0
    block_ids: list[int] = field(default_factory=list)


def slot_mapping(block_ids: list[int], positions: np.ndarray, block_size: int) -> np.ndarray:
    """요청 안의 위치를 KV cache 배열의 칸 번호로 바꾼다.

    Args:
        block_ids: 요청의 block table.
        positions: (n,) 요청 안의 위치. 0 이상, len(block_ids) * block_size 미만.
        block_size: block 하나의 token 수.

    Returns:
        (n,) 칸 번호. KV cache를 (block 수 × block_size) 칸으로 편 배열의 번호다.

    예:
        >>> slot_mapping([2, 7], np.array([0, 3, 4, 5]), 4).tolist()
        [8, 11, 28, 29]
    """
    table = np.asarray(block_ids, dtype=np.int64)  # (num_blocks_of_req,)
    # 몇 번째 block인지(위치 // block_size)로 block id를 찾고, block 안의 칸(위치 % block_size)을 더한다.
    return table[positions // block_size] * block_size + positions % block_size


@dataclass
class ModelRunnerOutput:
    """step 하나의 계산 결과와, 그 과정을 들여다보기 위한 값.

    Attributes:
        sampled_token_ids: 요청 이름 → 이번에 나온 token id 목록(하나 또는 빈 목록).
        input_ids: (N,) 이번 step의 모델 입력. N = 계산한 token 수의 합.
        positions: (N,) 입력 행마다 요청 안에서의 위치.
        hidden_shape: hidden states의 shape. (N, 1024).
        logits_shape: logits의 shape. (sample한 요청 수, 151936). sample한 요청이 없으면 (0, 151936).
        logits_rows: 요청 이름 → logits를 만든 hidden 행의 번호(입력 안에서 0부터).
    """

    sampled_token_ids: dict[str, list[int]]
    input_ids: np.ndarray
    positions: np.ndarray
    hidden_shape: tuple[int, int]
    logits_shape: tuple[int, int]
    logits_rows: dict[str, int]


class ModelRunner:
    """가짜 모델 하나를 들고 step마다 입력을 만들어 돌리는 model runner.

    Args:
        model: 돌릴 모델. 실제 규모 예제에서는 계산을 건너뛰는 NullModel.
        num_blocks: KV cache 전체의 block 수. scheduler의 KVCacheManager와 같아야 한다.
        block_size: block 하나의 token 수.

    불변식:
        - 요청마다 block table이 num_computed_tokens개 위치를 모두 덮는다.
        - KV cache 배열은 (2, num_blocks, block_size, 32)이다. NullModel이면 배열을 만들지 않는다.

    예:
        scheduler가 {"req-0": 5}를 주면 입력 5행, hidden (5, 1024), logits (1, 151936),
        token 하나가 나온다. 다음 step에 {"req-0": 1}이면 입력 1행(위치 5)이다.
    """

    def __init__(self, model: FakeModel | NullModel, num_blocks: int, block_size: int) -> None:
        self.model = model
        self.block_size = block_size
        # 계산을 건너뛰는 모델이면 Key·Value가 모두 0이라 적어 둘 까닭이 없다. 큰 block 수에서 메모리를 아낀다.
        self.kv_cache: np.ndarray | None = None
        if isinstance(model, FakeModel):
            # 실제: layer마다 (2, num_blocks, block_size, num_kv_heads, head_dim) bf16 텐서 하나.
            shape = (2, num_blocks, block_size, FAKE_KV_DIM)
            self.kv_cache = np.zeros(shape, np.float32)  # (2, num_blocks, block_size, 32)
        # 요청 이름 → 그 요청의 상태. 실제 vLLM의 InputBatch와 요청 상태 표에 해당한다.
        self.requests: dict[str, CachedRequestState] = {}
        # execute_model과 sample_tokens 사이에 넘길 값. 실제 vLLM도 두 함수를 나눠 부른다.
        self._pending: tuple[SchedulerOutput, np.ndarray, dict[str, int]] | None = None
        self._last_inputs: tuple[np.ndarray, np.ndarray] | None = None

    def _update_states(self, so: SchedulerOutput) -> None:
        """scheduler가 보낸 요청 정보로 자기 표를 맞춘다."""
        # 선점된 요청: 상태를 지운다. block은 이미 다른 요청에게 갔을 수 있다.
        for req_id in so.preempted_req_ids:
            self.requests.pop(req_id, None)
        # waiting에서 들어온 요청: token id와 block table을 받아 등록한다.
        # 선점 뒤 다시 들어온 요청은 이미 낸 출력 token도 이어 붙여 함께 다시 계산한다.
        for new in so.scheduled_new_reqs:
            self.requests[new.request_id] = CachedRequestState(
                token_ids=list(new.prompt_token_ids) + list(new.output_token_ids),
                num_computed_tokens=new.num_computed_tokens,
                block_ids=list(new.block_ids),
            )
        # 아는 요청: 계산을 마친 token 수를 맞추고 새 block을 block table 뒤에 붙인다.
        cached = so.scheduled_cached_reqs
        rows = zip(
            cached.request_ids, cached.num_computed_tokens, cached.new_block_ids, strict=True
        )
        for req_id, n_computed, new_blocks in rows:
            st = self.requests[req_id]
            st.num_computed_tokens = n_computed
            st.block_ids.extend(new_blocks)

    def _forward_one(self, st: CachedRequestState, n: int) -> tuple[np.ndarray, np.ndarray]:
        """요청 하나의 다음 n 위치를 계산하고 KV cache block에 적는다.

        Returns:
            (hidden, positions). hidden은 (n, 1024), positions는 (n,).
        """
        start = st.num_computed_tokens
        positions = np.arange(start, start + n)  # (n,)
        token_ids = np.asarray(st.token_ids[start : start + n])  # (n,)
        if self.kv_cache is None:
            # NullModel: 앞 위치의 Key·Value가 모두 0이라 모으지도 적지도 않는다.
            empty = np.zeros((0, FAKE_KV_DIM), np.float32)
            hidden, _, _ = self.model.forward(token_ids, positions, empty, empty)
            st.num_computed_tokens = start + n
            return hidden, positions
        # block 배열을 칸 하나가 위치 하나인 배열로 편다. reshape는 복사하지 않으므로 여기 적으면 원본에 적힌다.
        flat = self.kv_cache.reshape(2, -1, FAKE_KV_DIM)  # (2, num_blocks * block_size, 32)
        # 앞 위치들의 Key·Value를 block에서 모은다. block이 흩어져 있어도 위치 순서대로 읽힌다.
        past = slot_mapping(st.block_ids, np.arange(start), self.block_size)  # (start,)
        # 실제: 모든 요청을 한 번의 forward로 계산하고, attention kernel이 block table로 바로 읽는다.
        hidden, new_k, new_v = self.model.forward(
            token_ids, positions, flat[KEY, past], flat[VALUE, past]
        )
        # 이번 위치의 Key·Value를 자기 block의 칸에 적는다. 다음 step의 attention이 이것을 읽는다.
        slots = slot_mapping(st.block_ids, positions, self.block_size)  # (n,)
        flat[KEY, slots] = new_k  # (n, 32)
        flat[VALUE, slots] = new_v  # (n, 32)
        st.num_computed_tokens = start + n
        return hidden, positions

    def execute_model(self, so: SchedulerOutput) -> None:
        """이번 step의 token들로 모델을 돌린다. 결과는 sample_tokens가 꺼내 간다."""
        self._update_states(so)
        hidden_parts: list[np.ndarray] = []
        ids_parts: list[np.ndarray] = []
        pos_parts: list[np.ndarray] = []
        last_rows: dict[str, int] = {}
        row = 0
        # scheduler가 정한 순서대로 요청을 이어 붙인다. 이 순서가 입력 행의 순서다.
        for req_id, n in so.num_scheduled_tokens.items():
            st = self.requests[req_id]
            # 이번에 계산할 위치: 계산을 마친 다음 위치부터 n개.
            ids_parts.append(
                np.asarray(st.token_ids[st.num_computed_tokens : st.num_computed_tokens + n])
            )
            hidden, positions = self._forward_one(st, n)
            # 이 요청의 마지막 입력 행. sample할 때 이 행만 쓴다.
            last_rows[req_id] = row + n - 1
            row += n
            hidden_parts.append(hidden)
            pos_parts.append(positions)
        hidden_all = np.concatenate(hidden_parts) if hidden_parts else np.zeros((0, 0))  # (N, 1024)
        self._pending = (so, hidden_all, last_rows)
        self._last_inputs = (
            np.concatenate(ids_parts) if ids_parts else np.zeros(0, int),  # (N,)
            np.concatenate(pos_parts) if pos_parts else np.zeros(0, int),  # (N,)
        )

    @property
    def last_input_ids(self) -> np.ndarray:
        """가장 최근 execute_model의 입력 token id. (N,)"""
        assert self._last_inputs is not None, "execute_model 먼저"
        return self._last_inputs[0]

    @property
    def last_positions(self) -> np.ndarray:
        """가장 최근 execute_model의 입력 위치. (N,)"""
        assert self._last_inputs is not None, "execute_model 먼저"
        return self._last_inputs[1]

    @property
    def last_hidden_shape(self) -> tuple[int, ...]:
        """가장 최근 execute_model이 만든 hidden states의 shape. (N, 1024). sample_tokens 전까지만 있다."""
        assert self._pending is not None, "execute_model 먼저"
        return tuple(self._pending[1].shape)

    def sample_tokens(self) -> ModelRunnerOutput:
        """prompt를 끝까지 계산한 요청마다 다음 token 하나를 고른다."""
        assert self._pending is not None and self._last_inputs is not None, "execute_model 먼저"
        so, hidden_all, last_rows = self._pending
        # 지금까지 쌓인 token을 모두 계산한 요청만 sample한다.
        # prompt를 나눠 계산하는 중인 요청은 마지막 위치가 아직 prompt 중간이라 다음 token이 없다.
        # 실제: 이런 요청도 sample은 하고 결과를 버린다(discard_sampled_tokens_req_indices).
        ready = [r for r in so.num_scheduled_tokens if self._is_caught_up(r)]
        rows = [last_rows[r] for r in ready]
        # 요청마다 마지막 위치 한 행만 logits로 간다. 앞 위치의 hidden은 KV cache를 적는 데만 쓰였다.
        last_hidden = hidden_all[rows]  # (k, 1024)
        logits = self.model.compute_logits(last_hidden)  # (k, 151936)
        # 실제: temperature, top-p, top-k를 적용해 확률로 뽑는다. 여기서는 가장 큰 값을 고른다(greedy).
        next_ids = logits.argmax(axis=1) if ready else np.zeros(0, int)  # (k,)
        sampled: dict[str, list[int]] = {r: [] for r in so.num_scheduled_tokens}
        for req_id, tok in zip(ready, next_ids, strict=True):
            sampled[req_id] = [int(tok)]
            # 고른 token을 자기 표에도 붙인다. 다음 step의 입력 token id는 여기서 나온다.
            self.requests[req_id].token_ids.append(int(tok))
        input_ids, positions = self._last_inputs
        self._pending = None
        return ModelRunnerOutput(
            sampled_token_ids=sampled,
            input_ids=input_ids,
            positions=positions,
            hidden_shape=(int(hidden_all.shape[0]), self.model.config.hidden_size),
            logits_shape=(len(ready), self.model.config.vocab_size),
            logits_rows={r: last_rows[r] for r in ready},
        )

    def _is_caught_up(self, req_id: str) -> bool:
        """이 요청의 모든 token을 계산했으면 True."""
        st = self.requests[req_id]
        return st.num_computed_tokens == len(st.token_ids)

    def remove_request(self, req_id: str) -> None:
        """끝난 요청의 상태를 지운다. block은 scheduler가 이미 돌려받았다."""
        self.requests.pop(req_id, None)

    def kv_len(self, req_id: str) -> int:
        """이 요청의 KV cache에 적힌 위치 수."""
        return self.requests[req_id].num_computed_tokens

    def read_kv(self, req_id: str) -> tuple[np.ndarray, np.ndarray]:
        """이 요청이 KV cache block에 적은 Key·Value를 위치 순서대로 모아 돌려준다. 각각 (kv_len, 32). 앞 16열이 layer 0, 뒤 16열이 layer 1이다."""
        assert self.kv_cache is not None, "NullModel은 KV cache를 적지 않는다"
        st = self.requests[req_id]
        flat = self.kv_cache.reshape(2, -1, FAKE_KV_DIM)  # (2, num_blocks * block_size, 32)
        slots = slot_mapping(st.block_ids, np.arange(st.num_computed_tokens), self.block_size)
        return flat[KEY, slots], flat[VALUE, slots]
