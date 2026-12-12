"""단계 폴더마다 같은 이름의 패키지 mini_agent를 테스트하게 해 주는 pytest 설정.

이 프로젝트는 step01~step06이 모두 `mini_agent`라는 패키지를 가진다.
앞 단계의 코드를 복사해 키우므로, 단계끼리 diff를 떠 보면 무엇이 더해졌는지 보인다.
대신 한 번의 `pytest`로 여섯 단계를 모두 돌리면, 먼저 import한 단계의
`mini_agent`가 sys.modules에 남아 다음 단계의 테스트가 엉뚱한 코드를 쓰게 된다.

그래서 테스트 파일 하나를 모으기(collect) 직전에
1. sys.modules에서 `mini_agent`와 그 아래 모듈을 모두 지우고,
2. 그 테스트 파일이 속한 단계 폴더를 sys.path 맨 앞에 둔다.
테스트 파일은 맨 위에서 import하므로, 모으는 순간 자기 단계의 코드를 붙잡는다.
함수 안에서 늦게 import하면 이 보장이 깨지므로 테스트에서는 그렇게 쓰지 않는다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 이 파일이 있는 폴더. 그 아래 "stepNN-이름" 폴더가 단계 하나다.
PROJECT_DIR = Path(__file__).resolve().parent
PACKAGE = "mini_agent"


def _step_dir_of(path: Path) -> Path | None:
    """path가 속한 단계 폴더(step01-… 같은)를 돌려준다. 단계 밖이면 None."""
    for parent in [path, *path.parents]:
        # 단계 폴더는 프로젝트 폴더 바로 아래에 있고 이름이 "step"으로 시작한다.
        if parent.parent == PROJECT_DIR and parent.name.startswith("step"):
            return parent
    return None


def pytest_collectstart(collector: pytest.Collector) -> None:
    """테스트 파일을 모으기 직전에 그 파일의 단계 코드를 import할 수 있게 한다."""
    # 파일(Module) 단위만 본다. 폴더(Dir, Package)를 모을 때는 아무것도 import하지 않는다.
    if not isinstance(collector, pytest.Module):
        return
    step_dir = _step_dir_of(Path(collector.path))
    if step_dir is None:
        return
    # 앞 단계의 mini_agent를 잊게 한다. 이미 모은 테스트는 자기 모듈 객체를 붙잡고 있어 영향이 없다.
    for name in list(sys.modules):
        if name == PACKAGE or name.startswith(PACKAGE + "."):
            del sys.modules[name]
    # 다른 단계 폴더가 sys.path에 남아 있으면 지우고, 이 단계 폴더를 맨 앞에 둔다.
    sys.path[:] = [p for p in sys.path if _step_dir_of(Path(p).resolve()) is None]
    sys.path.insert(0, str(step_dir))
