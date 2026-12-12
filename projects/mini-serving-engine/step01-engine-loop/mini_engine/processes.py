"""`vllm serve` 옵션에 따라 프로세스가 몇 개 생기는지 센다.

vLLM V1은 HTTP와 문장을 다루는 API server와, step 루프를 도는 engine core를 다른 프로세스로 나눈다.
GPU가 여럿이면 GPU마다 worker 프로세스가 붙는다. 세는 규칙은 vLLM 문서 Architecture Overview의
"Process Count Summary"를 따른다.

    API server 수 + engine core 수(DP 크기) + GPU worker 수(DP × PP × TP) + (DP > 1이면 DP coordinator 1)

GPU가 한 장(world size 1)이면 executor가 "uni"가 되고, worker는 engine core 프로세스 안에 만들어진다.
그래서 따로 된 worker 프로세스가 없고 프로세스는 둘이다.

짝이 되는 실제 코드와 문서
- Architecture Overview: https://docs.vllm.ai/en/latest/design/arch_overview.html
- `UniProcExecutor`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/executor/uniproc_executor.py

실제 vLLM은 `--api-server-count`로 API server 수를 따로 정할 수 있다. 여기서도 인자로 받는다.
"""

from __future__ import annotations


def count_processes(
    tp: int = 1, dp: int = 1, pp: int = 1, api_server_count: int | None = None
) -> dict[str, int]:
    """프로세스 종류별 수와 합을 돌려준다.

    Args:
        tp: tensor parallel 크기(-tp). 1 이상.
        dp: data parallel 크기(-dp). 1 이상.
        pp: pipeline parallel 크기(-pp). 1 이상.
        api_server_count: API server 수. None이면 DP 크기와 같게 둔다.

    Returns:
        {"api_server": …, "engine_core": …, "gpu_worker": …, "dp_coordinator": …, "total": …}

    예:
        >>> count_processes()["total"]
        2
        >>> count_processes(tp=4)["total"]
        6
        >>> count_processes(tp=2, dp=4)["total"]
        17
    """
    if min(tp, dp, pp) < 1:
        raise ValueError("tp, dp, pp는 1 이상이어야 한다")
    # API server 수의 기본값은 DP 크기다(Architecture Overview, Process Count Summary).
    api = dp if api_server_count is None else api_server_count
    # engine core는 DP rank마다 하나다.
    engine_core = dp
    world_size = dp * pp * tp
    # GPU 한 장이면 worker가 engine core 안에 있다(UniProcExecutor). 따로 세지 않는다.
    gpu_worker = 0 if world_size == 1 else world_size
    # DP가 2 이상이면 rank들의 step을 맞추는 coordinator가 하나 더 뜬다.
    dp_coordinator = 1 if dp > 1 else 0
    total = api + engine_core + gpu_worker + dp_coordinator
    return {
        "api_server": api,
        "engine_core": engine_core,
        "gpu_worker": gpu_worker,
        "dp_coordinator": dp_coordinator,
        "total": total,
    }
