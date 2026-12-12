"""lesson 폴더마다 따로 있는 모듈을 테스트하게 해 주는 pytest 설정.

이 트랙의 lesson은 `01-prefill-decode/`처럼 이름에 `-`가 들어간 폴더라 패키지로 import할 수 없다.
그래서 테스트 파일 하나를 모으기(collect) 직전에
1. 다른 lesson 폴더에서 온 모듈(`run`, `solutions.check` 같은 같은 이름의 모듈)을 sys.modules에서 지우고,
2. 그 테스트 파일이 속한 lesson 폴더를 sys.path 맨 앞에 둔다.
테스트 파일은 맨 위에서 import하므로, 모으는 순간 자기 lesson의 코드를 붙잡는다.

pytest는 저장소 루트의 설정대로 `--import-mode=importlib`로 돈다. 이 방식은 테스트 폴더를
sys.path에 넣지 않으므로 이 파일이 그 일을 대신한다.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

# 이 파일이 있는 폴더. 그 바로 아래 "NN-이름" 폴더가 lesson 하나다.
TRACK_DIR = Path(__file__).resolve().parent
# lesson 폴더 이름의 꼴: 두 자리 번호 + "-" + 이름. 예) 01-prefill-decode
LESSON_NAME = re.compile(r"^\d\d-")


def _lesson_dir_of(path: Path) -> Path | None:
    """path가 속한 lesson 폴더를 돌려준다. lesson 밖이면 None."""
    for parent in [path, *path.parents]:
        if parent.parent == TRACK_DIR and LESSON_NAME.match(parent.name):
            return parent
    return None


def _forget_other_lessons(keep: Path) -> None:
    """keep이 아닌 lesson 폴더에서 import한 모듈을 sys.modules에서 지운다."""
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        lesson = _lesson_dir_of(Path(file).resolve())
        # 다른 lesson의 run.py, solutions/check.py가 남아 있으면 이름이 같은 다음 lesson의 것을 가린다.
        if lesson is not None and lesson != keep:
            del sys.modules[name]


def pytest_collectstart(collector: pytest.Collector) -> None:
    """테스트 파일을 모으기 직전에 그 파일의 lesson 코드를 import할 수 있게 한다."""
    # 파일(Module) 단위만 본다. 폴더를 모을 때는 아무것도 하지 않는다.
    if not isinstance(collector, pytest.Module):
        return
    lesson_dir = _lesson_dir_of(Path(collector.path).resolve())
    if lesson_dir is None:
        return
    _forget_other_lessons(lesson_dir)
    # 다른 lesson 폴더가 sys.path에 남아 있으면 지우고, 이 lesson 폴더를 맨 앞에 둔다.
    sys.path[:] = [p for p in sys.path if _lesson_dir_of(Path(p).resolve()) is None]
    sys.path.insert(0, str(lesson_dir))
