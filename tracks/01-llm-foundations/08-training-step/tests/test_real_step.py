"""학습 한 step의 메모리 규칙과 GPU 기록(logs/)을 지킨다. Qwen3 loss는 모델 파일이 있을 때만."""

import pytest
import torch
from lm_loss import hf_vs_numpy_loss
from real_step import build, one_step
from step_log import PHASES, parse

MIB = 2**20


def test_tiny_step_cpu():
    model, ids = build("tiny", "cpu")
    records, s = one_step(model, ids, "cpu")
    # 다섯 줄 가운데 시간을 재는 네 단계가 이 순서로 기록된다
    assert [r.phase for r in records] == list(PHASES)
    # 작은 Qwen3(무작위 weight, seed 0): loss 6.9070 -> 6.9027, parameter 226,688개
    assert (round(s["loss_before"], 4), round(s["loss_after"], 4)) == (6.9070, 6.9027)
    assert s["num_params"] == 226_688
    # AdamW 첫 step은 weight 하나를 lr(1e-5)만큼 옮긴다
    assert s["probe_max_move"] == pytest.approx(1e-5, rel=0.01)


def test_gpu_log_values():
    log = parse()
    # 기록의 장치는 일반 표현만 쓴다
    assert "24GB GPU 한 장" in log.header
    # Qwen3-0.6B: parameter 596,049,920개(lesson 06), float32 weight 2,273.8 MiB, token 42개
    assert (log.num_params, log.weights_mib, log.num_tokens) == (596_049_920, 2273.8, 42)
    assert round(log.num_params * 4 / MIB, 1) == log.weights_mib
    # loss 3.9132 -> 2.5049(같은 문장으로 한 step)
    assert (log.loss_before, log.loss_after) == (3.9132, 2.5049)


def test_gpu_log_memory_rule():
    log = parse()
    # gradient는 weight와 같은 크기, AdamW 상태(exp_avg, exp_avg_sq)는 weight의 2배(소수 첫째 자리 반올림 차 0.1)
    assert log.grad_mib == log.weights_mib
    assert log.adam_mib == pytest.approx(2 * log.weights_mib, abs=0.15)
    # step 뒤 할당 = weight + gradient + AdamW 상태(+ 작은 여분), zero_grad가 gradient를 비운다
    assert log.gpu_mib["step"] - log.gpu_mib["zero_grad"] == pytest.approx(log.grad_mib, abs=1)
    # 최대 할당 11,395.5 MiB는 weight의 약 5배
    assert round(log.peak_mib / log.weights_mib, 1) == 5.0


def test_qwen3_loss_matches(qwen3_dir, qwen3_model):
    import real_model

    tok = real_model.load_hf_tokenizer(qwen3_dir)
    ids = tok("The cat sat down", return_tensors="pt").input_ids
    hf, ours = hf_vs_numpy_loss(qwen3_model, ids)
    # HF의 labels=ids loss와, 한 칸 밀어 numpy로 낸 cross-entropy가 같다(float32 차이 1e-3 안)
    assert hf == pytest.approx(ours, abs=1e-3)
    # token 4개에서 문제 3개, loss 6.755
    assert round(hf, 3) == 6.755 and ids.shape[1] == 4
    assert torch.is_tensor(ids)
