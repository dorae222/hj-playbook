"""tracks/05-rag의 pytest 설정: 공용 폴더와 lesson 폴더를 import 경로에 넣는다.

lesson마다 모듈 이름이 다르다(bm25.py, similarity.py, hybrid.py …). 그래서 폴더를 모두 sys.path에
넣어도 이름이 부딪치지 않는다. 뒤 lesson은 앞 lesson의 모듈을 그대로 import해 쓴다
(예: 03-hybrid-search의 hybrid.py가 01-bm25의 bm25.py를 쓴다).
"""

from __future__ import annotations

import sys
from pathlib import Path

TRACK_DIR = Path(__file__).resolve().parent
# 공용 폴더 하나와 "NN-이름" 꼴의 lesson 폴더들. 번호 순서대로 넣는다.
_DIRS = [TRACK_DIR / "shared"] + sorted(
    p for p in TRACK_DIR.iterdir() if p.is_dir() and p.name[:2].isdigit()
)
for _d in reversed(_DIRS):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
