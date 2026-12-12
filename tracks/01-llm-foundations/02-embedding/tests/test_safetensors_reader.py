"""safetensors_reader.py가 글 「HuggingFace에서 받은 모델 폴더에는…」의 byte 위치와 Qwen3 숫자를 내는지 지킨다."""

import json

import numpy as np
from embedding import TOY_E
from safetensors_reader import (
    bf16_to_f32,
    qwen3_param_count,
    raw_view,
    read_header,
    read_rows,
    write_f32,
)

# 글의 장난감 모델: Embedding 4 × 4, q_proj 단위행렬, norm 1
TOY_TENSORS = {
    "model.embed_tokens.weight": TOY_E,
    "model.layers.0.self_attn.q_proj.weight": np.eye(4, dtype=np.float32),
    "model.norm.weight": np.ones(4, dtype=np.float32),
}


def test_toy_file_layout(tmp_path):
    raw = write_f32(tmp_path / "model.safetensors", TOY_TENSORS)
    # 글: 파일 432 byte, header 길이 N = 280, buffer는 288 byte에서 시작
    assert len(raw) == 432
    n, meta, infos = read_header(tmp_path / "model.safetensors")
    assert (n, meta) == (280, {"format": "pt"})
    emb = infos["model.embed_tokens.weight"]
    # 글: embed_tokens는 buffer의 [0, 64), 곧 파일의 288 byte부터
    assert (emb.start, emb.end, emb.row_bytes) == (288, 352, 16)
    # 글: id 2(고양이) 행은 파일의 320~335 byte, hex 33 33 33 3f …
    assert raw[320:336].hex(" ") == "33 33 33 3f 33 33 33 3f 00 00 00 00 cd cc cc 3d"
    np.testing.assert_array_equal(read_rows(tmp_path / "model.safetensors", emb, [2])[0], TOY_E[2])


def test_hand_written_file_equals_library(tmp_path):
    from safetensors.numpy import save_file

    hand = write_f32(tmp_path / "hand.safetensors", TOY_TENSORS)
    save_file(TOY_TENSORS, str(tmp_path / "lib.safetensors"), metadata={"format": "pt"})
    # 글: 손으로 쓴 파일과 라이브러리가 쓴 파일은 byte까지 같다
    assert hand == (tmp_path / "lib.safetensors").read_bytes()


def test_bf16_is_top_half_of_f32():
    # 0x3F80 = 1.0, 0xC000 = -2.0, 0x3E80 = 0.25: float32 비트의 위 16 bit
    bits = np.array([0x3F80, 0xC000, 0x3E80], dtype=np.uint16)
    np.testing.assert_array_equal(bf16_to_f32(bits), [1.0, -2.0, 0.25])


def test_qwen3_header_numbers(qwen3_dir):
    path = qwen3_dir / "model.safetensors"
    n, meta, infos = read_header(path)
    # 글: header 길이 35,552 byte(앞 35,560 byte만 받으면 목록을 본다), tensor 311개, 모두 BF16
    assert (n, len(infos)) == (35_552, 311)
    assert {i.dtype for i in infos.values()} == {"BF16"}
    # 글: 파일의 tensor를 모두 더하면 751,632,384개, 데이터 1,503,264,768 byte
    assert sum(i.numel for i in infos.values()) == 751_632_384
    data = sum(i.end - i.start for i in infos.values())
    assert data == 1_503_264_768
    # 8 + N + 데이터 = 파일 크기(빈틈이 없다)
    assert 8 + n + data == path.stat().st_size == 1_503_300_328
    # 글: q_proj는 (16 × 128) × 1,024 = [2048, 1024]로 hidden보다 크다
    assert infos["model.layers.0.self_attn.q_proj.weight"].shape == (2048, 1024)


def test_qwen3_params_from_config(qwen3_dir):
    cfg = json.loads((qwen3_dir / "config.json").read_text())
    count = qwen3_param_count(cfg)
    # 글: Embedding 155,582,464, layer 하나 15,730,944, 합 596,049,920
    assert count == {"embed": 155_582_464, "layer": 15_730_944, "total": 596_049_920}
    # 글: 파일과의 차이는 정확히 Embedding 하나(lm_head를 따로 저장)
    assert 751_632_384 - count["total"] == count["embed"]


def test_qwen3_rows_match_library(qwen3_dir):
    import real_model

    path = qwen3_dir / "model.safetensors"
    _, _, infos = read_header(path)
    emb = infos["model.embed_tokens.weight"]
    ids = [0, 151_645, 151_668, 151_935]  # 첫 id, <|im_end|>, 마지막 추가 token, 마지막 행
    library = real_model.load_tensor(qwen3_dir, emb.name)[ids]
    # 손으로 읽은 bf16 행이 safetensors 라이브러리(torch)가 읽은 값과 같다
    np.testing.assert_array_equal(read_rows(path, emb, ids), library)
    # 글: tie_word_embeddings인데 파일의 lm_head.weight는 embed_tokens와 byte까지 같다
    assert np.array_equal(raw_view(path, emb), raw_view(path, infos["lm_head.weight"]))
