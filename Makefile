# hj-playbook 공통 명령
# make setup : 의존성 설치(uv, Python 3.12, 모든 묶음)
# make test  : lint(ruff check, ruff format --check)와 pytest
# make fmt   : ruff format으로 코드와 노트북 형식 맞추기
# make nb    : 모든 노트북을 위에서 아래로 다시 실행해 출력까지 저장
# make nb P=projects/mini-serving-engine/step03-preemption : 한 폴더의 노트북만

P ?= projects tracks

.PHONY: setup test lint fmt nb

setup:
	uv sync --all-groups

test: lint
	uv run pytest

lint:
	uv run ruff check
	uv run ruff format --check

fmt:
	uv run ruff format
	uv run ruff check --fix

nb:
	find $(P) -name "*.ipynb" -not -path "*/.ipynb_checkpoints/*" | sort | while read nb; do \
		echo "실행: $$nb"; \
		uv run jupyter nbconvert --to notebook --execute --inplace "$$nb" || exit 1; \
	done
