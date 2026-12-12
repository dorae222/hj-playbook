"""block hash: 꽉 찬 block마다 그 block과 앞 block들의 token으로 만든 값.

block i의 hash는 block i-1의 hash(부모)와 block i의 token으로 만든다.

    hash_0 = H(시작값, block 0의 token)
    hash_i = H(hash_{i-1}, block i의 token)

부모 hash가 앞 token 전체를 담으므로, 두 요청의 block i hash가 같으면 처음부터 block i 끝까지의
token이 모두 같다고 본다. 그래서 앞 block부터 hash 표에서 찾다가 처음 없는 곳에서 멈추면 된다.

짝이 되는 실제 코드: vLLM `hash_block_tokens`, `get_request_block_hasher`
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L747
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L1013

실제 vLLM은 sha256 같은 hash 함수로 (부모 hash, token tuple, extra key)를 hash하고, 시작값 NONE_HASH를
따로 정하고, 요청이 길어질 때마다 새로 꽉 찬 block의 hash만 더해 request.block_hashes에 둔다.
여기서는 Python 내장 hash로 (부모 hash, token tuple)을 hash하고, 부를 때마다 처음부터 다시 센다.
hash 함수와 extra key는 다음 단계(prefix cache)에서 바꾼다.
"""

from __future__ import annotations

from collections.abc import Sequence

# 첫 block의 부모 자리에 넣는 시작값. 실제: NONE_HASH(PYTHONHASHSEED나 고정 문자열에서 만든 값).
ROOT_PARENT_HASH = 0


def hash_block_tokens(parent_block_hash: int | None, block_token_ids: Sequence[int]) -> int:
    """block 하나의 hash. 부모 hash와 이 block의 token id로 만든다.

    Args:
        parent_block_hash: 앞 block의 hash. 첫 block이면 None.
        block_token_ids: 이 block의 token id. 꽉 찬 block이라 길이가 block_size다.

    Returns:
        정수 hash. 같은 입력이면 실행할 때마다 같다(int와 tuple의 hash는 PYTHONHASHSEED와 상관없다).

    예:
        >>> hash_block_tokens(None, [1, 2]) == hash_block_tokens(None, [1, 2])
        True
    """
    parent = ROOT_PARENT_HASH if parent_block_hash is None else parent_block_hash
    return hash((parent, tuple(block_token_ids)))


def block_hashes_for(token_ids: Sequence[int], block_size: int) -> list[int]:
    """token id 목록에서 꽉 찬 block마다 hash를 앞에서부터 만든다. 남는 token은 hash하지 않는다.

    Args:
        token_ids: 요청의 token id(prompt + 출력).
        block_size: block 하나의 token 수. 1 이상.

    Returns:
        길이 len(token_ids) // block_size의 hash 목록.

    예: token 10개, block 4 → hash 2개(token 0~3, 4~7). token 8, 9는 셋째 block을 채우지 못한다.
    """
    hashes: list[int] = []
    parent = None
    # 꽉 찬 block만 센다. 실제: "We only cache full blocks".
    for start in range(0, len(token_ids) // block_size * block_size, block_size):
        parent = hash_block_tokens(parent, token_ids[start : start + block_size])
        hashes.append(parent)
    return hashes
