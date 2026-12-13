"""CI용 노트북 확인: 위에서 아래로 다시 실행해 오류가 없는지 본다.

노트북 metadata에 `"hj_playbook": {"ci_execute": false}`가 있으면 실행하지 않고 형식(nbformat)만 확인한다.
실제 모델과 데이터를 받아 오래 계산하는 노트북이 여기에 든다. 그 까닭은 같은 metadata의 `reason`에 적는다.
로컬에서는 `make nb`가 모든 노트북을 실행한다.

쓰는 법: uv run python tools/check_notebooks.py projects tracks
"""

import json
import subprocess
import sys
from pathlib import Path

import nbformat


def notebooks(roots: list[str]) -> list[Path]:
    """roots 아래의 노트북을 이름 순으로 모은다(체크포인트 폴더는 뺀다)."""
    found = []
    for root in roots:
        found += [p for p in Path(root).rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts]
    return sorted(found)


def ci_execute(path: Path) -> bool:
    """metadata의 hj_playbook.ci_execute가 false가 아니면 실행한다."""
    meta = json.loads(path.read_text(encoding="utf-8")).get("metadata", {})
    return meta.get("hj_playbook", {}).get("ci_execute", True)


def main(roots: list[str]) -> int:
    failed = 0
    for path in notebooks(roots):
        if not ci_execute(path):
            nbformat.validate(nbformat.read(path, as_version=4))
            print(f"형식만 확인: {path}")
            continue
        print(f"실행: {path}", flush=True)
        cmd = ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--stdout", str(path)]
        if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode != 0:
            print(f"실패: {path}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["projects", "tracks"]))
