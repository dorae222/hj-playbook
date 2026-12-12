"""token 표(data/tokens.json)를 진짜 tokenizer로 다시 잰다.

테스트와 노트북은 tokenizer 없이 돈다. 대신 글자마다 미리 잰 token 수를 data/tokens.json에서 찾는다.
글자를 바꾸면 표에 없는 글자가 생기고, 테스트가 MissingTokenCount로 멈춘다. 그때 이렇게 한다.

    # 1. 기록 모드로 테스트를 돌려 표에 없는 글자를 모은다(그동안 그 글자의 수는 0으로 센다).
    AH_RECORD_TOKENS=/tmp/new.jsonl uv run pytest
    # 2. 모은 글자를 재서 표에 넣는다.
    uv run --with tokenizers==0.22.2 --with tiktoken==0.12.0 python tools/measure_tokens.py \
        --qwen3-tokenizer ~/work/qwen3/tokenizer.json --add /tmp/new.jsonl

잰 글자는 data/token_texts.jsonl에도 남는다. 이 파일만 있으면 표 전체를 처음부터 다시 잴 수 있다.
--add 없이 돌리면 그 파일의 글자를 모두 다시 재서 표를 새로 쓴다.

실제 tokenizer:
- qwen3: Hugging Face Qwen/Qwen3-8B의 tokenizer.json. Qwen3-0.6B와 어휘와 special token이 같다.
  https://huggingface.co/Qwen/Qwen3-8B
- o200k_base: tiktoken 0.12.0. https://github.com/openai/tiktoken
special token(<|im_start|> 등)은 글자 속에 있으면 token 하나로 센다. 서버가 prompt를 셀 때와 같다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Iterable
from importlib import metadata
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TABLE = PROJECT / "data" / "tokens.json"
TEXTS = PROJECT / "data" / "token_texts.jsonl"


def text_key(text: str) -> str:
    """mini_agent.tokens.text_key와 같은 열쇠. sha256의 앞 16자리."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read_jsonl(path: Path) -> list[dict[str, str]]:
    """{"encoding": ..., "text": ...} 줄들을 읽는다. 파일이 없으면 빈 목록."""
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def unique(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """같은 (encoding, text)는 하나만 남긴다. 처음 본 차례를 지킨다."""
    seen: set[tuple[str, str]] = set()
    out = []
    for r in rows:
        k = (r["encoding"], r["text"])
        if k not in seen:
            seen.add(k)
            out.append({"encoding": r["encoding"], "text": r["text"]})
    return out


def counters(qwen3_tokenizer: str | None) -> dict[str, Callable[[str], int]]:
    """구역 이름 → 글자 하나의 token 수를 세는 함수. 필요한 라이브러리가 없으면 그 구역은 빠진다."""
    out: dict[str, Callable[[str], int]] = {}
    if qwen3_tokenizer:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(Path(qwen3_tokenizer).expanduser()))
        # add_special_tokens=False: Qwen3에는 BOS가 없어 결과는 같지만, 뜻을 분명히 해 둔다.
        out["qwen3"] = lambda t: len(tok.encode(t, add_special_tokens=False).ids)
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        out["o200k_base"] = lambda t: len(enc.encode(t, allowed_special="all"))
    except ImportError:
        pass
    return out


def versions() -> dict[str, str]:
    """표에 남길 라이브러리 버전."""
    out = {}
    for name in ("tokenizers", "tiktoken"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def build(rows: list[dict[str, str]], count: dict[str, Callable[[str], int]]) -> dict[str, dict]:
    """글자들을 재서 표를 만든다. 셀 수 없는 구역의 글자가 있으면 멈춘다."""
    table: dict[str, dict] = {
        "_meta": {
            "key": "sha256(utf-8 text)[:16]",
            "qwen3": "Qwen/Qwen3-8B tokenizer.json (Qwen3-0.6B와 같은 어휘)",
            "o200k_base": "tiktoken o200k_base",
            "versions": versions(),
        }
    }
    for r in rows:
        enc = r["encoding"]
        if enc not in count:
            raise SystemExit(f"{enc} 구역을 셀 tokenizer가 없다. 인자나 --with를 확인한다.")
        table.setdefault(enc, {})[text_key(r["text"])] = count[enc](r["text"])
    for enc in ("qwen3", "o200k_base"):
        table[enc] = dict(sorted(table.get(enc, {}).items()))
    return table


def main() -> None:
    """인자를 읽어 표를 다시 쓴다."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--qwen3-tokenizer", help="Qwen3의 tokenizer.json 경로")
    p.add_argument("--add", type=Path, help="기록 모드로 모은 JSON Lines 파일")
    args = p.parse_args()
    rows = unique(read_jsonl(TEXTS) + (read_jsonl(args.add) if args.add else []))
    table = build(rows, counters(args.qwen3_tokenizer))
    TEXTS.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    TABLE.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sizes = {k: len(v) for k, v in table.items() if not k.startswith("_")}
    print(f"글자 {len(rows)}개를 쟀다: {sizes}")


if __name__ == "__main__":
    main()
