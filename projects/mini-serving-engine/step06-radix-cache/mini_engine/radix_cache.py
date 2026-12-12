"""SGLang식 radix tree prefix cache: 끝난 요청의 token 열을 tree에 남기고 새 요청이 그 token을 따라 내려간다.

앞 단계(step05)의 vLLM은 꽉 찬 block마다 hash를 만들어 hash 표에서 찾았다. SGLang은 prefix를 찾을 때
block hash를 쓰지 않는다. tree의 node 하나가 이어진 token 열(key)과 그 token들의 KV 자리(value)를 들고,
새 요청은 root에서부터 자식의 첫 token(page 크기가 1보다 크면 첫 page)으로 자식을 골라 내려간다.

- 찾기(`match_prefix`): 같은 token이 이어지는 데까지 내려가고, 자식의 중간에서 갈라지면 그 자식을 둘로
  나눈다(`_split_node`). 지나온 node의 value를 이은 것이 hit이다.
- 넣기(`insert`): 찾기와 같은 길을 내려가다 남은 token을 새 leaf로 단다. 이미 있던 token 수를 돌려준다.
- 지우기(`evict`): 잠기지 않은 leaf를 마지막으로 쓴 시각이 이른 것부터 통째로 지운다. 지운 leaf의 부모가
  자식이 없어지고 잠기지 않았으면 그 부모도 후보에 든다.
- 잠그기(`inc_lock_ref`, `dec_lock_ref`): 실행 중인 요청이 쓰는 node부터 root까지 lock_ref를 올려 지우지 못하게 한다.

짝이 되는 실제 코드: SGLang `python/sglang/srt/mem_cache/radix_cache.py`, commit 9759145300115c5da65c24d0e8b9f43afbf5c413
https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L741
(`_match_prefix_helper` 741줄, `_split_node` 767줄, `_insert_helper` 795줄, `evict` 642줄, `inc_lock_ref` 672줄,
`dec_lock_ref` 687줄, `_delete_leaf` 870줄, `_update_leaf_status` 880줄, `RadixKey.child_key_at` 285줄)

실제 SGLang은 key가 `RadixKey`(token id, extra_key, cache_salt 등)이고 value가 GPU의 int64 tensor다.
여기서는 key를 token id 목록, value를 KV 자리 번호 목록으로 둔다. 시각도 `time.monotonic()` 대신 1씩
늘어나는 정수 시계를 쓴다. LRU에는 순서만 필요하기 때문이다.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field

# 0번 page는 비워 둔다. 출처: SGLang allocator는 0번 자리를 padding용으로 남기고 1번부터 나눠 준다.
# 실제: `TokenToKVPoolAllocator`의 free_pages가 1부터 시작한다. vLLM의 null block(0번)과 같은 구실이다.
RESERVED_PAGE = 0

# 실제 SGLang의 기본 page 크기. 출처: arg_groups/overrides.py `_page_size_default`(1752줄), 따로 정하지 않으면 1.
DEFAULT_PAGE_SIZE = 1

# 자식을 고르는 dict의 key. page 1이면 token id 하나, page가 크면 token id tuple, extra key가 있으면 (extra key, 그것).
ChildKey = Hashable


def page_aligned_len(num_tokens: int, page_size: int) -> int:
    """num_tokens를 page_size의 배수로 내려 맞춘 길이.

    예:
        >>> page_aligned_len(341, 64), page_aligned_len(341, 1), page_aligned_len(13, 4)
        (320, 341, 12)
    """
    # 실제: RadixKey.page_aligned(204줄). page 1이면 자르지 않는다.
    return num_tokens // page_size * page_size


def child_key(tokens: Sequence[int], page_size: int, extra_key: str | None = None) -> ChildKey:
    """tokens의 첫 page로 자식을 고를 dict key를 만든다.

    Args:
        tokens: 아직 맞추지 않은 token id 목록. 길이는 page_size 이상.
        page_size: page 하나의 token 수. 1이면 첫 token 하나가 key다.
        extra_key: LoRA·salt처럼 cache를 나눌 값. 다르면 같은 token이라도 다른 key가 된다.

    예:
        >>> child_key([7, 8, 9], 1), child_key([7, 8, 9, 10], 2), child_key([7], 1, "lora-a")
        (7, (7, 8), ('lora-a', 7))
    """
    # 첫 token(또는 첫 page) 하나로 자식을 바로 고르므로 모든 자식과 맞춰 볼 필요가 없다.
    plain = tokens[0] if page_size == 1 else tuple(tokens[:page_size])
    # 실제: extra_key가 있으면 (extra_key, plain)으로 묶는다(child_key_at 312줄). 그래서 가지를 나눠 쓰지 않는다.
    return plain if extra_key is None else (extra_key, plain)


def match_len(a: Sequence[int], b: Sequence[int], page_size: int) -> int:
    """a와 b가 앞에서부터 같은 token 수를 page_size의 배수로 내려 맞춘 값.

    예:
        >>> match_len([1, 2, 3, 4, 9], [1, 2, 3, 4, 5], 1), match_len([1, 2, 3, 9], [1, 2, 3, 4], 2)
        (4, 2)
    """
    n = 0
    # 실제: match_at은 창을 두 배씩 넓히며 비교한다(239줄). 결과는 한 token씩 세는 것과 같다.
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return page_aligned_len(n, page_size)


@dataclass(eq=False)
class TreeNode:
    """radix tree의 node 하나. root가 아니면 이어진 token 열 하나와 그 KV 자리를 담는다.

    Attributes:
        node_id: 만든 순서의 번호. 시각이 같을 때 heap에서 순서를 가르는 데 쓴다.
        key: 이 node가 담은 token id. root는 빈 목록. 길이는 page 크기의 배수다.
        value: key의 token마다 KV가 저장된 자리 번호. len(value) == len(key).
        children: 자식의 첫 page로 만든 key → 자식 node.
        parent: 부모 node. root는 None.
        lock_ref: 이 node를 지나는 실행 중 요청의 수. 0보다 크면 지우지 않는다.
        last_access_time: 마지막으로 찾거나 넣을 때 지나간 시각(정수 시계). LRU의 우선순위다.
        extra_key: 이 가지의 extra key. root에서 내려온 가지 전체가 같은 값을 쓴다.

    불변식:
        - 부모 node의 children[child_key(자식.key)] is 자식.
        - root가 아닌 node는 key가 비어 있지 않다.
    """

    node_id: int
    key: list[int] = field(default_factory=list)
    value: list[int] = field(default_factory=list)
    children: dict[ChildKey, TreeNode] = field(default_factory=dict)
    parent: TreeNode | None = None
    lock_ref: int = 0
    last_access_time: int = 0
    extra_key: str | None = None

    @property
    def is_leaf(self) -> bool:
        """자식이 없으면 True."""
        return not self.children


@dataclass
class MatchResult:
    """match_prefix의 결과.

    Attributes:
        slots: hit한 token의 KV 자리 번호. 길이가 hit token 수다.
        last_node: 마지막으로 내려간 node. 요청은 이 node를 잠근다. hit이 0이면 root.
    """

    slots: list[int]
    last_node: TreeNode

    @property
    def prefix_len(self) -> int:
        """hit token 수."""
        return len(self.slots)


@dataclass
class SplitEvent:
    """node 나누기 하나의 기록. 예제의 출력을 그릴 때 쓴다. 실제 SGLang에는 없다."""

    before: list[int]  # 나누기 전 node의 token 전체
    head: list[int]  # 위에 남는 새 node의 token
    tail: list[int]  # 아래로 내려간 원래 node의 token


@dataclass
class EvictEvent:
    """leaf 지우기 하나의 기록. 예제의 출력을 그릴 때 쓴다.

    실제: KV cache event(`kv_events.record_remove`)가 이 일을 맡는다.
    """

    key: list[int]  # 지운 leaf의 token
    value: list[int]  # 지운 leaf의 KV 자리. allocator로 돌아간다
    last_access_time: int  # 지울 때의 우선순위(마지막 사용 시각)


class SlotAllocator:
    """KV 자리를 page 단위로 나눠 주고 돌려받는 allocator.

    자리 번호 = page 번호 * page_size + page 안의 위치. 0번 page는 비워 둔다.

    Args:
        num_pages: 나눠 줄 page 수(0번 page는 빼고 센다). 1 이상.
        page_size: page 하나의 token 수. 1 이상.

    예(자리 30개, page 1):
        >>> a = SlotAllocator(30, 1)
        >>> a.alloc(3), a.available_size()
        ([1, 2, 3], 27)
    """

    def __init__(self, num_pages: int, page_size: int = DEFAULT_PAGE_SIZE) -> None:
        if num_pages < 1 or page_size < 1:
            raise ValueError("num_pages와 page_size는 1 이상이어야 한다")
        self.page_size = page_size
        self.num_pages = num_pages
        # 실제: free_pages tensor에서 앞쪽을 잘라 준다. 돌려받은 page는 뒤에 붙인다.
        self.free_pages: list[int] = list(range(RESERVED_PAGE + 1, num_pages + 1))

    def available_size(self) -> int:
        """지금 빈 자리 수(token 단위)."""
        return len(self.free_pages) * self.page_size

    def alloc_pages(self, num_pages: int) -> list[int] | None:
        """빈 page를 앞에서 num_pages개 꺼낸다. 모자라면 None이고 아무것도 바꾸지 않는다."""
        if num_pages > len(self.free_pages):
            return None
        pages, self.free_pages = self.free_pages[:num_pages], self.free_pages[num_pages:]
        return pages

    def release_pages(self, pages: Sequence[int]) -> None:
        """page를 돌려받아 빈 page 줄 뒤에 붙인다."""
        self.free_pages.extend(pages)

    def alloc(self, num_tokens: int) -> list[int] | None:
        """token num_tokens개의 자리를 page 단위로 꺼내 자리 번호를 돌려준다. 모자라면 None.

        num_tokens가 page의 배수가 아니면 마지막 page의 남는 자리도 함께 꺼낸다(돌려주는 목록은 page 전체).
        """
        pages = self.alloc_pages(-(-num_tokens // self.page_size))  # 올림 나눗셈
        return None if pages is None else self.slots_of(pages)

    def free(self, slots: Sequence[int]) -> None:
        """자리를 돌려받는다. slots는 page의 첫 자리부터 page 단위로 이어져 있어야 한다."""
        # page 단위로 꺼냈으므로 page의 첫 자리만 보면 page 번호를 안다.
        self.release_pages(self.pages_of(slots))

    def pages_of(self, slots: Sequence[int]) -> list[int]:
        """page 단위로 이어진 자리 번호 목록을 page 번호 목록으로 줄인다. 길이 len(slots) // page_size."""
        return [s // self.page_size for s in slots[:: self.page_size]]

    def slots_of(self, pages: Sequence[int]) -> list[int]:
        """page 번호 목록을 자리 번호 목록으로 펼친다. 길이 len(pages) * page_size."""
        return [p * self.page_size + i for p in pages for i in range(self.page_size)]


class RadixCache:
    """SGLang `RadixCache`를 줄인 radix tree.

    Args:
        allocator: KV 자리를 나눠 주는 allocator. 지운 leaf의 자리를 여기로 돌려준다.
        page_size: node를 나누고 hit을 맞추는 단위. 기본 1(SGLang 기본값).

    불변식:
        - evictable_size + protected_size == tree에 든 token 수.
        - 모든 node의 len(key)는 page_size의 배수다.
        - root의 lock_ref는 1이라 root는 지워지지 않는다.

    예(page 1, 자리 30개):
        >>> cache = RadixCache(SlotAllocator(30))
        >>> cache.insert([1, 2, 3, 4], [11, 12, 13, 14])
        0
        >>> cache.match_prefix([1, 2, 9]).slots
        [11, 12]
    """

    def __init__(self, allocator: SlotAllocator, page_size: int = DEFAULT_PAGE_SIZE) -> None:
        self.allocator = allocator
        self.page_size = page_size
        # 실제: time.monotonic(). 순서만 필요하므로 1씩 늘어나는 정수를 쓴다.
        self._clock = itertools.count(1)
        self._ids = itertools.count(0)
        self.root = self._new_node()
        # 실제: root_node.lock_ref = 1(434줄). root가 지우기 후보에 들지 않게 한다.
        self.root.lock_ref = 1
        self.evictable_size = 0  # 잠기지 않은 node의 token 수
        self.protected_size = 0  # 잠긴 node의 token 수
        self.split_log: list[SplitEvent] = []
        self.evict_log: list[EvictEvent] = []

    def _new_node(self, **kwargs: object) -> TreeNode:
        """새 node를 만든다. 실제 TreeNode처럼 만든 시각을 last_access_time에 넣는다."""
        node = TreeNode(next(self._ids), **kwargs)  # type: ignore[arg-type]
        node.last_access_time = next(self._clock)
        return node

    def total_size(self) -> int:
        """tree에 든 token 수."""
        return self.evictable_size + self.protected_size

    # ---- 찾기 ----

    def match_prefix(self, tokens: Sequence[int], extra_key: str | None = None) -> MatchResult:
        """tokens의 앞부분 가운데 tree에 있는 가장 긴 prefix를 찾는다.

        Args:
            tokens: 찾을 token id. 부르는 쪽이 찾는 길이의 상한(token 수 - 1)으로 잘라서 준다.
            extra_key: 요청의 extra key. 다른 extra key로 넣은 가지는 찾지 않는다.

        Returns:
            MatchResult. hit token 수는 page_size의 배수다. 갈라지는 곳이 node 중간이면 그 node를 나눈다.

        예: tree에 [S1~A2] 10 token이 있고 B(S1~S8, B1~B5)를 찾으면 [S1~S8]과 [A1 A2]로 나누고 hit 8.
        """
        # 실제: key.page_aligned(page_size)로 먼저 자른다(match_prefix 491줄).
        key = list(tokens[: page_aligned_len(len(tokens), self.page_size)])
        if not key:
            return MatchResult([], self.root)
        return self._match_prefix_helper(key, extra_key)

    def _match_prefix_helper(self, key: list[int], extra_key: str | None) -> MatchResult:
        """root에서부터 자식을 첫 page로 골라 같은 token이 이어지는 데까지 내려간다."""
        # 지나간 node는 모두 같은 시각을 받는다. LRU는 이 시각이 이른 leaf부터 지운다.
        t = next(self._clock)
        node = self.root
        node.last_access_time = t
        slots: list[int] = []
        while key:
            child = node.children.get(child_key(key, self.page_size, extra_key))
            # 첫 page로 시작하는 자식이 없으면 더 내려갈 길이 없다. 뒤에 같은 token이 있어도 못 찾는다.
            if child is None:
                break
            child.last_access_time = t
            n = match_len(child.key, key, self.page_size)
            if n < len(child.key):
                # 자식의 중간에서 갈라진다. 같은 부분까지를 새 node로 떼어 내고 멈춘다.
                node = self._split_node(child, n)
                slots.extend(node.value)
                break
            # 자식 전체가 같으면 그 자식으로 내려가 나머지 token으로 되풀이한다.
            slots.extend(child.value)
            node = child
            key = key[n:]
        return MatchResult(slots, node)

    def _split_node(self, child: TreeNode, split_len: int) -> TreeNode:
        """child를 앞 split_len token(새 node)과 나머지(원래 node)로 나눈다. 새 node를 돌려준다.

        KV를 새로 만들지 않고 key와 value 목록만 둘로 자른다. 그래서 가볍다.
        """
        parent = child.parent
        assert parent is not None and 0 < split_len < len(child.key)
        # 새 node가 위로 간다. 잠금 수는 child와 같다(child를 지나던 요청은 새 node도 지난다).
        head = self._new_node(
            key=child.key[:split_len],
            value=child.value[:split_len],
            parent=parent,
            lock_ref=child.lock_ref,
            extra_key=child.extra_key,
        )
        self.split_log.append(SplitEvent(list(child.key), head.key, child.key[split_len:]))
        child.key, child.value = child.key[split_len:], child.value[split_len:]
        child.parent = head
        head.children[child_key(child.key, self.page_size, child.extra_key)] = child
        # 부모 dict의 같은 key 자리를 새 node로 바꾼다. 첫 page가 같으므로 key도 같다.
        parent.children[child_key(head.key, self.page_size, head.extra_key)] = head
        return head

    # ---- 넣기 ----

    def insert(
        self, tokens: Sequence[int], slots: Sequence[int], extra_key: str | None = None
    ) -> int:
        """tokens와 그 KV 자리를 tree에 넣고, 이미 tree에 있던 앞 token 수를 돌려준다.

        Args:
            tokens: 넣을 token id. page_size의 배수로 내려 맞춰 넣는다.
            slots: tokens의 KV 자리 번호. 같은 길이.
            extra_key: 이 요청의 extra key.

        Returns:
            이미 있던 prefix 길이. 부르는 쪽은 그 구간의 자기 KV 자리를 중복이라 돌려준다.
        """
        n = page_aligned_len(len(tokens), self.page_size)
        key, value = list(tokens[:n]), list(slots[:n])
        t = next(self._clock)
        node = self.root
        node.last_access_time = t
        prefix_len = 0
        while key:
            child = node.children.get(child_key(key, self.page_size, extra_key))
            if child is None:
                break
            child.last_access_time = t
            m = match_len(child.key, key, self.page_size)
            prefix_len += m
            key, value = key[m:], value[m:]
            # 갈라지는 곳이 node 중간이면 찾기와 같이 나눈다.
            node = self._split_node(child, m) if m < len(child.key) else child
        if key:
            # 남은 token은 새 leaf 하나가 통째로 담는다. 잠기지 않았으므로 지울 수 있는 크기에 더한다.
            leaf = self._new_node(key=key, value=value, parent=node, extra_key=extra_key)
            node.children[child_key(key, self.page_size, extra_key)] = leaf
            self.evictable_size += len(key)
        return prefix_len

    # ---- 지우기 ----

    def evictable_leaves(self) -> list[TreeNode]:
        """지금 지울 수 있는 leaf: 자식이 없고 lock_ref가 0인 node."""
        # 실제: _update_leaf_status(880줄)가 evictable_leaves 집합을 늘 고쳐 둔다. 여기서는 그때그때 훑는다.
        out: list[TreeNode] = []
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            if node.is_leaf and node.lock_ref == 0:
                out.append(node)
            stack.extend(node.children.values())
        return out

    def evict(self, num_tokens: int) -> int:
        """잠기지 않은 leaf를 마지막 사용 시각이 이른 것부터 통째로 지워 num_tokens 이상을 비운다.

        Returns:
            실제로 지운 token 수. 잠긴 node만 남으면 num_tokens보다 적을 수 있고, leaf를 자르지 않으므로
            더 많을 수도 있다.

        예: E를 위해 3 token이 모자라도 [C1~C22] leaf 22 token을 통째로 지운다.
        """
        # 실제 기본 전략은 LRU: get_priority(node) = node.last_access_time(evict_policy.py 18줄).
        heap = [(n.last_access_time, n.node_id, n) for n in self.evictable_leaves()]
        heapq.heapify(heap)
        evicted = 0
        while evicted < num_tokens and heap:
            t, _, leaf = heapq.heappop(heap)
            self.allocator.free(leaf.value)
            evicted += len(leaf.value)
            self._delete_leaf(leaf)
            self.evict_log.append(EvictEvent(list(leaf.key), list(leaf.value), t))
            parent = leaf.parent
            # 자식이 모두 지워진 부모는 이제 leaf다. 잠기지 않았으면 후보에 넣는다. root는 lock_ref 1이라 빠진다.
            if parent is not None and parent.is_leaf and parent.lock_ref == 0:
                heapq.heappush(heap, (parent.last_access_time, parent.node_id, parent))
        return evicted

    def _delete_leaf(self, node: TreeNode) -> None:
        """leaf를 부모의 children에서 빼고 지울 수 있는 크기에서 덜어 낸다."""
        assert node.parent is not None and node.is_leaf
        del node.parent.children[child_key(node.key, self.page_size, node.extra_key)]
        self.evictable_size -= len(node.key)

    # ---- 잠그기 ----

    def inc_lock_ref(self, node: TreeNode) -> int:
        """node부터 root 바로 아래까지 lock_ref를 1씩 올린다. 지울 수 있는 크기의 변화량(0 이하)을 돌려준다."""
        delta = 0
        while node is not self.root:
            # 처음 잠기는 node는 지울 수 있는 쪽에서 잠긴 쪽으로 옮겨 센다.
            if node.lock_ref == 0:
                self.evictable_size -= len(node.key)
                self.protected_size += len(node.key)
                delta -= len(node.key)
            node.lock_ref += 1
            assert node.parent is not None
            node = node.parent
        return delta

    def dec_lock_ref(self, node: TreeNode) -> int:
        """inc_lock_ref를 되돌린다. 지울 수 있는 크기의 변화량(0 이상)을 돌려준다."""
        delta = 0
        while node is not self.root:
            # 마지막 잠금이 풀리는 node는 다시 지울 수 있는 쪽으로 센다.
            if node.lock_ref == 1:
                self.evictable_size += len(node.key)
                self.protected_size -= len(node.key)
                delta += len(node.key)
            node.lock_ref -= 1
            assert node.parent is not None
            node = node.parent
        return delta

    # ---- 보기 ----

    def lines(self, span: Callable[[list[int]], str] = str, show_lock: bool = False) -> list[str]:
        """tree를 한 node에 한 줄씩 그린다. 자식은 부모보다 2칸 들여 쓴다.

        Args:
            span: token id 목록을 글자로 바꾸는 함수. 예제는 "[S1~S8]" 모양을 쓴다.
            show_lock: True면 잠긴 node에 lock_ref를 붙인다.

        예: ["[S1~S8] 8 token", "  [A1 A2] 2 token, leaf", "  [B1~B6] 6 token, leaf"]
        """
        out: list[str] = []
        stack = [(c, 0) for c in reversed(list(self.root.children.values()))]
        while stack:
            node, depth = stack.pop()
            text = f"{'  ' * depth}[{span(node.key)}] {len(node.key)} token"
            text += ", leaf" if node.is_leaf else ""
            text += f", lock_ref {node.lock_ref}" if show_lock and node.lock_ref else ""
            out.append(text)
            # 넣은 순서대로 그리려고 거꾸로 쌓는다.
            stack.extend((c, depth + 1) for c in reversed(list(node.children.values())))
        return out
