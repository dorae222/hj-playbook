"""실제 모델(Qwen3-0.6B, GPT-2)의 파일을 찾고 읽는 도우미. 모든 lesson이 같이 쓴다.

lesson마다 마지막 단계에서 손으로 짠 numpy 계산을 실제 모델의 값과 맞춰 본다.
그때 필요한 일(모델 폴더 찾기, config 읽기, tensor 하나 꺼내기, Hugging Face 모델 만들기)을
여기 한곳에 모았다.

- 모델 파일은 Hugging Face Hub의 commit을 고정해서 쓴다(아래 QWEN3, GPT2).
  같은 commit이면 누가 받아도 같은 숫자가 나온다.
- 기본값으로는 네트워크를 쓰지 않는다. 내 컴퓨터의 Hugging Face 캐시에 파일이 있을 때만 찾는다.
  받으려면 `python real_model.py --download`를 한 번 돌린다(Qwen3-0.6B 약 1.5GB, GPT-2 약 0.6GB).
- 파일이 없으면 find_local()이 None을 돌려주고, 테스트는 건너뛰고(skip),
  노트북은 "모델 파일이 없어 건너뜀"을 출력한다.

고정한 commit의 파일 목록:
- https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca
- https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ModelRef:
    """Hub 저장소 이름과 고정한 commit."""

    repo: str
    revision: str
    env_var: str  # 이 환경 변수에 폴더를 적으면 캐시 대신 그 폴더를 쓴다


# Qwen3-0.6B: 2025-07-26 commit. config는 vocab 151,936, hidden 1,024, layer 28.
QWEN3 = ModelRef("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "QWEN3_DIR")
# GPT-2(124M): 2024-02-19 commit. 블로그 글의 GPT-2 숫자는 이 commit에서 나왔다.
GPT2 = ModelRef("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", "GPT2_DIR")

# 받을 파일. 다른 형식(.bin, onnx)은 받지 않는다.
ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.txt"]


def find_local(ref: ModelRef) -> Path | None:
    """모델 폴더를 내 컴퓨터에서만 찾는다. 없으면 None."""
    override = os.environ.get(ref.env_var)
    if override:
        path = Path(override).expanduser()
        return path if (path / "config.json").exists() else None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    hit = try_to_load_from_cache(ref.repo, "config.json", revision=ref.revision)
    # 캐시에 없으면 None, "없다고 기록된" 파일이면 특별한 객체가 돌아온다. 둘 다 못 찾은 것이다.
    if not isinstance(hit, str):
        return None
    folder = Path(hit).parent
    return folder if (folder / "model.safetensors").exists() else None


def download(ref: ModelRef) -> Path:
    """고정한 commit의 파일을 Hugging Face 캐시로 받는다. 네트워크를 쓰는 유일한 함수다."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(ref.repo, revision=ref.revision, allow_patterns=ALLOW_PATTERNS))


def load_config(folder: Path) -> dict:
    """config.json을 dict로 읽는다."""
    return json.loads((folder / "config.json").read_text())


def load_tensor(folder: Path, name: str) -> np.ndarray:
    """model.safetensors에서 tensor 하나만 꺼내 float32 numpy 배열로 돌려준다.

    Qwen3-0.6B는 bfloat16으로 저장돼 있고 numpy에는 bfloat16이 없다.
    그래서 torch로 읽어 float32로 바꾼다. 손으로 읽는 방법은 lesson 02에서 짠다.
    """
    import torch
    from safetensors import safe_open

    with safe_open(str(folder / "model.safetensors"), framework="pt") as f:
        return f.get_tensor(name).to(torch.float32).numpy()


def load_hf_model(folder: Path):
    """Hugging Face 구현으로 모델을 float32, CPU, eager attention으로 만든다(비교의 기준).

    eager로 두는 까닭: attention weight를 꺼내 보려면 softmax를 직접 계산하는 구현이어야 한다.
    """
    import torch
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging

    logging.disable_progress_bar()  # 노트북 출력에 진행 막대가 남지 않게
    model = AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="eager"
    )
    return model.eval()


@contextmanager
def capture_attention() -> Iterator[dict[int, dict[str, np.ndarray]]]:
    """Qwen3의 eager attention 함수를 잠깐 감싸 layer마다 입력과 출력을 기록한다.

    기록(layer 번호 -> 이름 -> numpy, batch 축 0번만):
    - query [heads, T, head_dim], key·value [kv_heads, T, head_dim]: q_norm·k_norm과 RoPE를 지난 값
    - weights [heads, T, T]: softmax 뒤의 attention weight
    - output [T, heads, head_dim]: o_proj 앞의 출력
    왜 감싸는가: Qwen3Attention.forward는 이 함수를 호출할 때 이름으로 찾으므로(L255)
    모듈의 이름만 바꿔 두면 모델 코드를 고치지 않고 중간값을 본다.
    실제: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L177
    """
    from transformers.models.qwen3 import modeling_qwen3

    original = modeling_qwen3.eager_attention_forward
    records: dict[int, dict[str, np.ndarray]] = {}

    def wrapped(module, query, key, value, attention_mask, scaling, **kwargs):
        output, weights = original(module, query, key, value, attention_mask, scaling, **kwargs)
        tensors = {"query": query, "key": key, "value": value, "weights": weights, "output": output}
        records[module.layer_idx] = {k: t[0].detach().float().numpy() for k, t in tensors.items()}
        return output, weights

    modeling_qwen3.eager_attention_forward = wrapped
    try:
        yield records
    finally:
        modeling_qwen3.eager_attention_forward = original


def load_hf_tokenizer(folder: Path):
    """Hugging Face tokenizer(Rust 구현)를 만든다."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(folder)


def env_header() -> str:
    """노트북과 log 맨 위에 적는 환경 한 줄: 날짜, Python, 라이브러리 버전, 장치 종류."""
    parts = [f"날짜 {dt.date.today().isoformat()}", f"Python {platform.python_version()}"]
    parts.append(f"numpy {np.__version__}")
    for module in ("torch", "transformers", "tokenizers", "safetensors"):
        try:
            parts.append(f"{module} {__import__(module).__version__}")
        except ImportError:
            continue
    parts.append("장치 CPU(float32)")
    return ", ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 모델 파일 찾기와 받기")
    parser.add_argument("--download", action="store_true", help="두 모델을 캐시로 받는다")
    args = parser.parse_args()
    for ref in (QWEN3, GPT2):
        if args.download and find_local(ref) is None:
            download(ref)
        found = find_local(ref)
        print(f"{ref.repo}@{ref.revision[:7]}: {'있음' if found else '없음'}")


if __name__ == "__main__":
    main()
