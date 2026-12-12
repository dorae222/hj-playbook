"""track 전체의 pytest 설정: import 경로와 실제 모델 fixture.

lesson 폴더(01-tokenizer-bpe 같은)는 이름에 '-'가 있어 Python package가 될 수 없다.
그래서 모든 lesson 폴더와 track 폴더를 sys.path에 넣고, 모듈 이름은 track 안에서 겹치지 않게
지었다(bpe.py, embedding.py, attention.py …). 겹치지 않으므로 순서는 상관없다.

실제 모델(Qwen3-0.6B, GPT-2) 파일이 없으면 그 모델을 쓰는 테스트만 건너뛴다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TRACK_DIR = Path(__file__).resolve().parent
LESSON_DIRS = sorted(p for p in TRACK_DIR.iterdir() if p.is_dir() and p.name[:2].isdigit())
for path in [TRACK_DIR, *LESSON_DIRS]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import real_model  # noqa: E402  (위에서 sys.path를 고친 뒤에 import해야 한다)


@pytest.fixture(scope="session")
def qwen3_dir() -> Path:
    """Qwen3-0.6B 폴더. 없으면 이 fixture를 쓰는 테스트를 건너뛴다."""
    folder = real_model.find_local(real_model.QWEN3)
    if folder is None:
        pytest.skip("Qwen3-0.6B 파일이 없다: python real_model.py --download")
    return folder


@pytest.fixture(scope="session")
def gpt2_dir() -> Path:
    """GPT-2 폴더. 없으면 이 fixture를 쓰는 테스트를 건너뛴다."""
    folder = real_model.find_local(real_model.GPT2)
    if folder is None:
        pytest.skip("GPT-2 파일이 없다: python real_model.py --download")
    return folder


@pytest.fixture(scope="session")
def qwen3_model(qwen3_dir: Path):
    """Hugging Face Qwen3-0.6B(float32, eager). 여러 lesson이 같이 쓰므로 한 번만 만든다."""
    return real_model.load_hf_model(qwen3_dir)
