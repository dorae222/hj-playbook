"""safetensors 파일을 라이브러리 없이 읽고 쓴다: 8 byte 길이 + JSON header + byte buffer.

글 「HuggingFace에서 받은 모델 폴더에는 무엇이 들어 있을까?」의 손 계산을 코드로 옮겼다.
- 처음 8 byte: header 길이 N(little-endian u64)
- 그다음 N byte: JSON. tensor마다 dtype, shape, data_offsets(buffer 안의 [시작, 끝) byte)
- 나머지: 모든 tensor의 값을 이어 붙인 byte buffer. tensor 하나의 위치는 8 + N + offset

형식 설명: https://github.com/huggingface/safetensors (README "Format" 절)
줄인 것: dtype은 F32와 BF16만 읽는다. header 검사(겹침, 정렬)는 하지 않는다.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER_LEN_BYTES = 8  # 형식: header 길이를 담는 u64
HEADER_ALIGN = 8  # 라이브러리는 header를 공백으로 채워 8의 배수로 맞춘다
DTYPE_BYTES = {"F32": 4, "BF16": 2}  # 값 하나의 byte 수


@dataclass(frozen=True)
class TensorInfo:
    """header의 tensor 한 개. start, end는 파일 안의 절대 byte 위치다."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def row_bytes(self) -> int:
        """첫 축의 행 하나가 차지하는 byte 수."""
        return int(np.prod(self.shape[1:], dtype=np.int64)) * DTYPE_BYTES[self.dtype]

    @property
    def numel(self) -> int:
        """값의 개수."""
        return int(np.prod(self.shape, dtype=np.int64))


def read_header(path: Path) -> tuple[int, dict, dict[str, TensorInfo]]:
    """파일 앞부분만 읽어 (N, metadata, tensor 정보)를 돌려준다. 값은 읽지 않는다."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(HEADER_LEN_BYTES))
        header = json.loads(f.read(n))
    meta = header.pop("__metadata__", {})
    base = HEADER_LEN_BYTES + n  # byte buffer가 시작하는 파일 위치
    infos = {
        name: TensorInfo(name, h["dtype"], tuple(h["shape"]), base + h["data_offsets"][0],
                         base + h["data_offsets"][1])
        for name, h in header.items()
    }  # fmt: skip
    return n, meta, infos


def bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    """bfloat16 비트(uint16)를 float32로. bf16은 float32의 위 16 bit이므로 왼쪽으로 16 bit 민다."""
    return (raw.astype(np.uint32) << 16).view(np.float32)


def decode(data: bytes, dtype: str) -> np.ndarray:
    """byte를 float32 배열로 읽는다. safetensors는 little-endian이다."""
    if dtype == "F32":
        return np.frombuffer(data, dtype="<f4").copy()
    if dtype == "BF16":
        return bf16_to_f32(np.frombuffer(data, dtype="<u2"))
    raise ValueError(f"이 reader는 {dtype}를 읽지 않는다")


def read_rows(path: Path, info: TensorInfo, rows: list[int]) -> np.ndarray:
    """tensor의 행 몇 개만 파일에서 바로 읽는다. 행 i는 start + i * row_bytes에 있다."""
    out = []
    with open(path, "rb") as f:
        for row in rows:
            f.seek(info.start + row * info.row_bytes)
            out.append(decode(f.read(info.row_bytes), info.dtype))
    return np.stack(out)


def read_tensor(path: Path, info: TensorInfo) -> np.ndarray:
    """tensor 하나를 통째로 float32로 읽는다."""
    with open(path, "rb") as f:
        f.seek(info.start)
        return decode(f.read(info.end - info.start), info.dtype).reshape(info.shape)


def raw_view(path: Path, info: TensorInfo) -> np.memmap:
    """tensor의 byte를 복사 없이 본다(memmap). 큰 tensor 두 개를 byte로 비교할 때 쓴다."""
    return np.memmap(
        path, dtype=np.uint8, mode="r", offset=info.start, shape=(info.end - info.start,)
    )


def write_f32(path: Path, tensors: dict[str, np.ndarray], metadata: dict | None = None) -> bytes:
    """float32 tensor들을 손으로 safetensors 파일에 쓰고, 쓴 byte를 돌려준다.

    라이브러리와 같은 byte를 내려고 이름 순으로 놓고, JSON을 공백 없이 쓰고, 8의 배수로 채운다.
    """
    header: dict = {"__metadata__": metadata or {"format": "pt"}}
    buf = b""
    for name in sorted(tensors):
        data = np.ascontiguousarray(tensors[name], dtype="<f4").tobytes()
        shape = list(tensors[name].shape)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [len(buf), len(buf) + len(data)],
        }
        buf += data
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % HEADER_ALIGN)
    raw = struct.pack("<Q", len(text)) + text + buf
    path.write_bytes(raw)
    return raw


def qwen3_param_count(cfg: dict) -> dict[str, int]:
    """config.json의 숫자만으로 Qwen3의 parameter 수를 센다(lm_head는 embedding과 공유).

    layer 하나 = q, k, v, o + gate, up, down + norm 2개 + q_norm, k_norm.
    """
    h, inter, hd = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    q_dim, kv_dim = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
    attn = h * q_dim + 2 * h * kv_dim + q_dim * h
    layer = attn + 3 * h * inter + 2 * h + 2 * hd
    embed = cfg["vocab_size"] * h
    total = embed + cfg["num_hidden_layers"] * layer + h  # 마지막 h는 final norm
    return {"embed": embed, "layer": layer, "total": total}
