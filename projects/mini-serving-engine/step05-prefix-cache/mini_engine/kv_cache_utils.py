"""block hash: 꽉 찬 block마다 (부모 hash, 그 block의 token, extra key)를 sha256으로 hash한 값.

block i의 hash는 block i-1의 hash(부모 hash)와 block i의 token으로 만든다. 첫 block의 부모 자리에는
미리 정해 둔 시작 값 `NONE_HASH`를 넣는다.

    hash_0 = sha256(pickle((NONE_HASH, block 0의 token, extra key)))
    hash_i = sha256(pickle((hash_{i-1}, block i의 token, extra key)))

부모 hash에는 다시 그 앞의 부모 hash가 들어 있으므로, block hash 하나가 처음부터 그 block까지의 token
전체를 대표한다. 그래서 두 요청의 block i hash가 같으면 처음부터 block i 끝까지의 token과 extra key가
모두 같다고 본다. 같은 token이라도 앞의 token이 다르면 둘째 layer부터 Key·Value가 달라지기 때문이다.

extra key는 token이 같아도 KV가 달라지는 사정이다. 여기서는 둘을 둔다.
- LoRA: ("lora", 이름, 경로). 모든 block에 들어간다.
- cache_salt: ("cache_salt", 값). 첫 block에만 들어간다. 첫 hash가 바뀌면 사슬 전체가 바뀐다.

짝이 되는 실제 코드: vLLM `kv_cache_utils.py`와 `utils/hashing.py`
- `init_none_hash`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L144
- `generate_block_hash_extra_keys`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L677
- `hash_block_tokens`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L747
- `get_request_block_hasher`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L1013
- `sha256`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/utils/hashing.py#L26

실제 vLLM은 hash 방식으로 sha256(기본), sha256_cbor, xxhash, xxhash_cbor를 고를 수 있다.
xxhash 계열은 충돌을 찾기 어렵지 않아 시작 값을 프로세스마다 난수로 둔다. 멀티모달 입력과 prompt embedding도
extra key에 넣는다. 여기서는 sha256과, 부모 hash를 넣지 않으면 무엇이 틀리는지 보이는 비교용 방식
"tokens_only" 둘만 두고, extra key는 LoRA와 cache_salt만 둔다.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from mini_engine.request import Request

# block hash는 sha256의 32바이트 digest다. 실제: BlockHash = NewType("BlockHash", bytes).
BlockHash = bytes
# hash 방식. "sha256"은 실제 기본값, "tokens_only"는 부모 hash를 빼고 block의 token만 hash하는 비교용이다.
HashAlgo = Literal["sha256", "tokens_only"]
# 실제: CacheConfig.prefix_caching_hash_algo 기본값 "sha256"(config/cache.py 276줄, v0.11부터).
DEFAULT_HASH_ALGO: HashAlgo = "sha256"
# PYTHONHASHSEED가 없을 때 NONE_HASH를 만드는 고정 문자열. 실제: DEFAULT_NONE_HASH_SEED(kv_cache_utils.py 106줄).
DEFAULT_NONE_HASH_SEED = "vllm-none-hash"
# 글의 표처럼 hash를 짧게 보일 때 쓰는 앞 바이트 수. 32바이트 가운데 앞 4바이트.
SHORT_HASH_BYTES = 4


def sha256(obj: Any) -> BlockHash:
    """pickle로 바이트로 바꾼 뒤 SHA-256을 구한다.

    Args:
        obj: pickle할 수 있는 값. block hash에서는 (부모 hash, token tuple, extra key) 묶음이다.

    Returns:
        32바이트 digest.

    예:
        >>> len(sha256("vllm-none-hash"))
        32
    """
    # 실제: pickle.dumps(input, protocol=pickle.HIGHEST_PROTOCOL) 뒤 hashlib.sha256(...).digest().
    return hashlib.sha256(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)).digest()


def resolve_none_hash_seed() -> str:
    """NONE_HASH를 만들 시작 문자열. PYTHONHASHSEED가 있으면 그 값, 없으면 고정 문자열이다."""
    # 실제: 암호 hash(sha256)면 고정 문자열이라 따로 띄운 프로세스도 같은 내용에 같은 hash를 만든다.
    # xxhash처럼 암호 hash가 아니면 os.urandom으로 프로세스마다 다른 값을 쓴다.
    return os.getenv("PYTHONHASHSEED", DEFAULT_NONE_HASH_SEED)


NONE_HASH: BlockHash = sha256(resolve_none_hash_seed())


def init_none_hash() -> BlockHash:
    """환경 변수를 다시 읽어 NONE_HASH를 정한다. 엔진이 뜰 때 한 번 부르는 함수다.

    Returns:
        새 NONE_HASH(32바이트).
    """
    global NONE_HASH
    # 실제: EngineCore.__init__이 prefix caching을 켰을 때 init_none_hash(caching_hash_fn)를 부른다.
    NONE_HASH = sha256(resolve_none_hash_seed())
    return NONE_HASH


def hash_block_tokens(
    parent_block_hash: BlockHash | None,
    block_token_ids: Sequence[int],
    extra_keys: tuple[Any, ...] | None = None,
) -> BlockHash:
    """block 하나의 hash. (부모 hash, 이 block의 token tuple, extra key)를 sha256으로 hash한다.

    Args:
        parent_block_hash: 앞 block의 hash. 첫 block이면 None이고 NONE_HASH로 바꾼다.
        block_token_ids: 이 block의 token id. 꽉 찬 block이라 길이가 block_size다.
        extra_keys: LoRA, cache_salt 같은 extra key의 tuple. 없으면 None.

    Returns:
        32바이트 hash.

    예(글의 예제, S1~S4 = 1001~1004):
        >>> short_hash(hash_block_tokens(None, [1001, 1002, 1003, 1004]))
        'baa3d12f'
    """
    # 실제: "if not parent_block_hash: parent_block_hash = NONE_HASH"(kv_cache_utils.py 771줄).
    parent = parent_block_hash if parent_block_hash else NONE_HASH
    return sha256((parent, tuple(block_token_ids), extra_keys))


def hash_tokens_only(
    block_token_ids: Sequence[int], extra_keys: tuple[Any, ...] | None = None
) -> BlockHash:
    """비교용: 부모 hash 없이 block의 token과 extra key만 hash한다. 실제 vLLM에는 없다.

    앞의 token이 다른 두 block도 이 block의 token만 같으면 같은 hash가 나온다.

    예(글의 비교, S5~S8 = 1005~1008):
        >>> short_hash(hash_tokens_only([1005, 1006, 1007, 1008]))
        'fba6b4b1'
    """
    # extra key가 없으면 token tuple 하나만 hash한다. 글의 비교 값(fba6b4b1)이 이렇게 나온다.
    obj = tuple(block_token_ids) if extra_keys is None else (tuple(block_token_ids), extra_keys)
    return sha256(obj)


def short_hash(block_hash: BlockHash) -> str:
    """hash의 앞 4바이트를 16진수 8글자로. 글의 표에 적은 꼴이다."""
    return block_hash[:SHORT_HASH_BYTES].hex()


def block_extra_keys(request: Request, start_token_idx: int) -> tuple[Any, ...] | None:
    """block 하나의 extra key. LoRA는 모든 block에, cache_salt는 첫 block(시작 0)에만 넣는다.

    Args:
        request: extra key를 가진 요청.
        start_token_idx: 이 block의 첫 token 위치. block_size의 배수.

    Returns:
        extra key의 tuple. 넣을 것이 없으면 None.
    """
    keys: list[tuple[str, ...]] = []
    if request.lora is not None:
        # 실제: ("lora", lora_name, lora_path). 경로를 넣어 같은 이름이 다른 adapter를 가리키면 다른 hash가 된다.
        keys.append(("lora", *request.lora))
    if start_token_idx == 0 and request.cache_salt:
        # 실제: 첫 block에만 넣는다(kv_cache_utils.py 699~701줄). 사슬이라 뒤 block hash도 모두 바뀐다.
        keys.append(("cache_salt", request.cache_salt))
    return tuple(keys) if keys else None


def block_hashes_for(
    token_ids: Sequence[int],
    block_size: int,
    hash_algo: HashAlgo = DEFAULT_HASH_ALGO,
    first_extra_keys: tuple[Any, ...] | None = None,
) -> list[BlockHash]:
    """token id 목록에서 꽉 찬 block마다 hash를 앞에서부터 만든다. 남는 token은 hash하지 않는다.

    Args:
        token_ids: token id 목록.
        block_size: block 하나의 token 수. 1 이상.
        hash_algo: "sha256"(부모 hash를 잇는다) 또는 "tokens_only"(비교용).
        first_extra_keys: 첫 block에만 넣을 extra key. 예: (("cache_salt", "team-b"),).

    Returns:
        길이 len(token_ids) // block_size의 hash 목록.

    예: token 10개, block 4 → hash 2개(token 0~3, 4~7). token 8, 9는 셋째 block을 채우지 못한다.
    """
    hashes: list[BlockHash] = []
    parent: BlockHash | None = None
    # 꽉 찬 block만 센다. 실제: "We only hash full blocks".
    for i in range(len(token_ids) // block_size):
        block = token_ids[i * block_size : (i + 1) * block_size]
        extra = first_extra_keys if i == 0 else None
        if hash_algo == "tokens_only":
            parent = hash_tokens_only(block, extra)
        else:
            parent = hash_block_tokens(parent, block, extra)
        hashes.append(parent)
    return hashes


def get_request_block_hasher(
    block_size: int, hash_algo: HashAlgo = DEFAULT_HASH_ALGO
) -> Callable[[Request], list[BlockHash]]:
    """요청의 새로 꽉 찬 block에만 hash를 더 만드는 함수를 돌려준다.

    돌려준 함수는 request.block_hashes 뒤에 이어 붙일 hash 목록을 낸다. 이미 만든 hash는 다시 만들지 않는다.
    요청이 만들어질 때 한 번, 출력 token이 붙을 때마다 한 번 부른다.

    Args:
        block_size: block 하나의 token 수.
        hash_algo: hash 방식.

    Returns:
        (Request) -> 새 hash 목록.
    """

    def request_block_hasher(request: Request) -> list[BlockHash]:
        start = len(request.block_hashes) * block_size
        token_ids = request.all_token_ids
        parent = request.block_hashes[-1] if request.block_hashes else None
        new_hashes: list[BlockHash] = []
        # 실제: end_token_idx > num_tokens이면 멈춘다. 꽉 찬 block에만 hash가 붙는다.
        while start + block_size <= len(token_ids):
            block = token_ids[start : start + block_size]
            extra = block_extra_keys(request, start)
            if hash_algo == "tokens_only":
                parent = hash_tokens_only(block, extra)
            else:
                parent = hash_block_tokens(parent, block, extra)
            new_hashes.append(parent)
            start += block_size
        return new_hashes

    return request_block_hasher
