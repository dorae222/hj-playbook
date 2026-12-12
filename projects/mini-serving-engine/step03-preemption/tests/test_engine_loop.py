"""요청 하나가 step 루프를 지나는 모습이 글의 표와 같은지 본다.

글: "vLLM에서 요청 하나는 어느 함수들을 지날까? (API server에서 model runner까지)"
예제: prompt "The capital of France is"(5 token), max_tokens 3, token budget 2048.
"""

from mini_engine.api_server import ApiServer, ToyTokenizer
from mini_engine.config import EngineConfig
from mini_engine.engine_core import EngineCore
from mini_engine.request import Request
from mini_engine.scenarios import EXAMPLE_PROMPT, EXAMPLE_PROMPT_IDS, trace_single_request


def test_prompt_token_ids():
    # 글: Qwen3-0.6B tokenizer가 예제 문장을 5개의 token id로 나눈다.
    assert ToyTokenizer().encode(EXAMPLE_PROMPT) == [785, 6722, 315, 9625, 374]


def test_three_steps_for_three_tokens():
    records = trace_single_request(prompt_len=5, max_tokens=3, budget=2048)
    # 글의 표: step 1은 {req-0: 5}, step 2와 3은 {req-0: 1}. token 3개에 step 3번.
    assert [r.num_scheduled_tokens for r in records] == [{"req-0": 5}, {"req-0": 1}, {"req-0": 1}]
    # 글: 모델이 계산한 위치는 모두 7개(5 + 1 + 1).
    assert sum(r.num_scheduled_tokens["req-0"] for r in records) == 7


def test_positions_per_step():
    records = trace_single_request(prompt_len=5, max_tokens=3, budget=2048)
    # 글의 표: 위치는 step 1에 0~4, step 2에 5, step 3에 6.
    # 나온 token이 다음 step의 입력이 되므로 위치가 하나씩 이어진다.
    assert [r.positions["req-0"] for r in records] == [(0, 4), (5, 5), (6, 6)]


def test_prompt_ids_sent_only_on_first_step():
    records = trace_single_request(prompt_len=5, max_tokens=3, budget=2048)
    # 글의 표: scheduler가 넘기는 prompt token id는 5개, 0개, 0개.
    # 둘째 step부터는 이미 아는 요청이라 바뀐 값만 보낸다.
    assert [r.prompt_ids_sent["req-0"] for r in records] == [5, 0, 0]


def test_hidden_and_logits_shapes():
    records = trace_single_request(prompt_len=5, max_tokens=3, budget=2048)
    # 글의 표: hidden states는 [계산한 token 수, 1024]. 1024는 Qwen3-0.6B의 hidden_size.
    assert [r.hidden_shape for r in records] == [(5, 1024), (1, 1024), (1, 1024)]
    # 글의 표: logits는 마지막 위치 한 행에서만 만들어 늘 [1, 151936]. 151936은 vocab 크기.
    assert all(r.logits_shape == (1, 151936) for r in records)


def test_logits_come_from_last_position_only():
    core = EngineCore(EngineConfig(max_num_batched_tokens=2048))
    core.add_request(Request("req-0", EXAMPLE_PROMPT_IDS, max_tokens=3))
    so = core.scheduler.schedule()
    core.model_runner.execute_model(so)
    mro = core.model_runner.sample_tokens()
    # 글: 첫 step의 hidden states 5행 가운데 logits로 가는 것은 마지막 위치(4)의 한 행뿐이다.
    assert mro.logits_rows == {"req-0": 4}
    # 글: 그 행으로 만든 logits는 [1, 151936].
    assert mro.logits_shape == (1, 151936)


def test_kv_cache_holds_all_computed_positions():
    records = trace_single_request(prompt_len=5, max_tokens=3, budget=2048)
    # 글: 다섯 위치의 Key와 Value는 모두 KV cache에 적히고 다음 step의 attention이 읽는다.
    # 그래서 step 1 뒤에 5, step 2 뒤에 6, step 3 뒤에 7개가 적혀 있다.
    assert [r.kv_len["req-0"] for r in records] == [5, 6, 7]


def test_one_token_per_step_after_prompt():
    records = trace_single_request(prompt_len=5, max_tokens=3, budget=2048)
    # 글: prompt를 끝까지 계산한 step부터 step마다 token이 하나씩 나온다.
    assert [len(r.new_token_ids["req-0"]) for r in records] == [1, 1, 1]
    # 셋째 token이 나온 step에서 요청이 끝난다.
    assert records[-1].finished == ["req-0"]


def test_api_server_round_trip():
    server = ApiServer(EngineCore(EngineConfig(max_num_batched_tokens=2048)))
    completion = server.generate(EXAMPLE_PROMPT, max_tokens=3)
    # API server가 tokenize한 결과가 engine core로 넘어간다.
    assert completion.prompt_token_ids == [785, 6722, 315, 9625, 374]
    # 출력 token 3개를 만드는 데 step 3번.
    assert len(completion.output_token_ids) == 3
    assert completion.num_steps == 3
    # detokenize는 API server 쪽에서 한다. 출력 id를 문장으로 바꾼 결과가 비지 않는다.
    assert completion.text


def test_same_seed_same_tokens():
    a = trace_single_request(5, 3, 2048, seed=0)
    b = trace_single_request(5, 3, 2048, seed=0)
    # 성질: seed를 고정하면 몇 번을 돌려도 같은 token이 나온다(재현성).
    assert [r.new_token_ids for r in a] == [r.new_token_ids for r in b]
