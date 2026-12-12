"""lesson 02 과제의 답을 코드로 확인한다. lesson 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

from paged_kv import (
    GIB,
    GPU_BLOCK_SIZE,
    REQUESTS,
    SCHEDULE,
    KVCacheManager,
    blocks_to_tokens_gib,
    fill_ratio,
    kv_bytes_per_token,
    replay,
)

# 과제 2: CPU 글의 예. 메모리 한도 4 GiB, warmup 뒤 엔진이 쓰는 2.78 GiB(글의 로그), Qwen2.5-0.5B.
CPU_LIMIT_GIB = 4.0
CPU_ENGINE_GIB = 2.78
CPU_UNIT = 128
# 과제 3: lesson 06의 FP8 KV cache 기록(logs/l06-kvfp8.server-excerpt.log)과 BF16 기록(lesson 02, util 0.35).
FP8_BLOCKS = 1504
BF16_BLOCKS = 856


def first_failing_step(num_blocks: int, block_size: int) -> int | None:
    """SCHEDULE을 따라가다 block이 모자라 처음 멈추는 step. 끝까지 돌면 None."""
    kv = KVCacheManager(num_blocks, block_size)
    computed: dict[str, int] = {}
    for step, (scheduled, finished) in enumerate(SCHEDULE, start=1):
        try:
            for rid, n in scheduled.items():
                computed[rid] = computed.get(rid, 0) + n
                kv.allocate(rid, computed[rid])
        except ValueError:
            # 실제: 스케줄러는 이 전에 요청을 넣지 않거나 다른 요청을 preemption한다(lesson 07).
            return step
        for rid in finished:
            kv.free(rid)
    return None


def min_blocks(block_size: int) -> int:
    """글의 순서를 끝까지 돌리는 가장 작은 block 수(null block 포함)."""
    n = 2
    while first_failing_step(n, block_size) is not None:
        n += 1
    return n


def fill_of(block_size: int) -> float:
    """block_size일 때 여섯 step 합계의 찬 비율(찬 칸 / block이 잡은 칸)."""
    _, log = replay(num_blocks=64, block_size=block_size)
    max_len = max(p + g for _, p, g in REQUESTS.values())
    rows = fill_ratio(log, block_size, max_len)
    return sum(r.stored for r in rows) / sum(r.held for r in rows)


def main() -> None:
    """과제마다 답을 계산해 출력하고, answers.md의 값과 같은지 assert로 확인한다."""
    # 과제 1: block 8개(null 포함 → 쓸 수 있는 7개)면 step 5에서 8개가 필요해 멈춘다.
    print(f"과제 1: block 8개면 step {first_failing_step(8, 4)}에서 멈춤, 최소 {min_blocks(4)}개")
    assert first_failing_step(8, 4) == 5
    assert min_blocks(4) == 9
    # block_size 2면 block은 더 많이 필요하지만 칸 수로는 더 적다.
    print(f"        block_size 2: 최소 {min_blocks(2)}개, 찬 비율 {fill_of(2):.1%}")
    assert min_blocks(2) == 14
    assert round(fill_of(2) * 100, 1) == 93.8

    # 과제 2: KV cache 100,000 token에 필요한 예산과 util. 엔진 몫은 util에 상관없이 거의 같다고 본다.
    per_cpu = kv_bytes_per_token(24, 2, 64)
    need_gib = 100_000 * per_cpu / GIB
    util = (CPU_ENGINE_GIB + need_gib) / CPU_LIMIT_GIB
    print(f"과제 2: KV {need_gib:.2f} GiB가 필요, util {util:.3f} 이상")
    assert round(need_gib, 2) == 1.14
    assert 0.98 < util < 0.99
    # 0.425는 예산 1.70 GiB가 엔진 몫보다 작아 KV cache 자리가 음수다.
    assert 0.425 * CPU_LIMIT_GIB - CPU_ENGINE_GIB < 0

    # 과제 3: FP8 KV cache는 token 하나가 BF16의 절반이다. 그런데 token 수는 2배가 아니다.
    per_fp8 = kv_bytes_per_token(28, 8, 128, dtype_bytes=1)
    tok8, gib8 = blocks_to_tokens_gib(FP8_BLOCKS, GPU_BLOCK_SIZE, per_fp8)
    tok16, gib16 = blocks_to_tokens_gib(BF16_BLOCKS, GPU_BLOCK_SIZE, kv_bytes_per_token(28, 8, 128))
    print(
        f"과제 3: FP8 {per_fp8:,} B/token, {tok8:,} token = {gib8:.2f} GiB (BF16 {gib16:.2f} GiB)"
    )
    print(f"        token 비 {tok8 / tok16:.2f}배 = 2 × {gib8 / gib16:.3f}")
    assert per_fp8 == 57_344
    assert tok8 == 96_256 and round(gib8, 2) == 5.14
    assert round(tok8 / tok16, 2) == 1.76
    # KV cache에 쓴 GiB가 0.71 GiB 줄었다. FP8 run은 warmup 뒤 남은 메모리가 그만큼 적었다.
    assert round(gib16 - gib8, 2) == 0.71
    print("모두 맞다")


if __name__ == "__main__":
    main()
