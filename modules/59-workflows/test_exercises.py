import json


def _d(content=None, role=None):
    delta = {}
    if role:
        delta["role"] = role
    if content is not None or role is None:
        delta["content"] = content
    return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]})


# ---------------------------------------------------------------- sse_text
def test_sse_text_joins_deltas(impl):
    lines = [_d(role="assistant"), "", _d("Hel"), _d("lo"), ": keep-alive", _d(None), _d(", world"), "data: [DONE]"]
    assert impl.sse_text(lines) == "Hello, world"


def test_sse_text_skips_usage_chunk_and_empty(impl):
    usage = "data: " + json.dumps({"choices": [], "usage": {"completion_tokens": 3}})
    assert impl.sse_text([_d("a"), usage, _d("b")]) == "ab"
    assert impl.sse_text([]) == ""


# ---------------------------------------------------------------- tool_messages
def _call(i, name, args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": args}}


def test_tool_messages_runs_calls_in_order(impl):
    fns = {"add": lambda a, b: a + b, "hello": lambda name: f"hi {name}"}
    msg = {"role": "assistant", "content": None,
           "tool_calls": [_call(1, "add", '{"a": 2, "b": 5}'), _call(2, "hello", '{"name": "Ana"}')]}
    out = impl.tool_messages(msg, fns)
    assert out == [{"role": "tool", "tool_call_id": "c1", "content": "7"},
                   {"role": "tool", "tool_call_id": "c2", "content": "hi Ana"}]


def test_tool_messages_errors_become_content(impl):
    def boom():
        raise ValueError("nope")
    fns = {"boom": boom, "add": lambda a, b: a + b}
    msg = {"tool_calls": [_call(1, "boom", "{}"), _call(2, "missing", "{}"), _call(3, "add", "{not json"),
                          _call(4, "add", '{"a": 1, "b": 1}')]}
    out = impl.tool_messages(msg, fns)
    assert [json.loads(o["content"]).get("error", "").split(":")[0] if o["content"].startswith("{") else o["content"]
            for o in out] == ["ValueError", "KeyError", "JSONDecodeError", "2"]
    assert impl.tool_messages({"role": "assistant", "content": "hi"}, fns) == []
    assert impl.tool_messages({"tool_calls": None}, fns) == []


# ---------------------------------------------------------------- schema_errors
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["item", "quantity", "tags"],
          "properties": {"item": {"type": "string"}, "quantity": {"type": "integer"},
                         "currency": {"type": "string", "enum": ["USD", "EUR"]},
                         "tags": {"type": "array", "items": {"type": "string"}}, "price": {"type": "number"}}}


def test_schema_valid(impl):
    assert impl.schema_errors({"item": "lamp", "quantity": 2, "tags": ["a"], "price": 3, "currency": "EUR"}, SCHEMA) == []


def test_schema_reports_every_error_with_paths(impl):
    errs = impl.schema_errors({"item": 5, "quantity": 2.0, "tags": ["a", 3], "currency": "JPY", "extra": 1}, SCHEMA)
    paths = sorted(e.split(":")[0] for e in errs)
    assert paths == ["$", "$.currency", "$.item", "$.quantity", "$.tags[1]"]


def test_schema_bool_is_not_a_number_and_missing_required(impl):
    errs = impl.schema_errors({"item": "x", "quantity": True, "price": False}, SCHEMA)
    assert sorted(e.split(":")[0] for e in errs) == ["$", "$.price", "$.quantity"]
    assert impl.schema_errors([1], SCHEMA)[0].startswith("$")


# ---------------------------------------------------------------- top_k_cosine
def test_top_k_cosine(impl):
    docs = [[1, 0], [0, 1], [1, 1], [-1, 0], [0, 0]]
    assert impl.top_k_cosine([1, 0.1], docs, 3) == [0, 2, 1]
    assert impl.top_k_cosine([2, 2], docs, 2) == [2, 0]          # [1,0] and [0,1] tie: lower index first
    assert len(impl.top_k_cosine([1, 0], docs, 9)) == 5
    assert impl.top_k_cosine([0, 0], docs, 2) == [0, 1]


# ---------------------------------------------------------------- best_concurrency
RUNS = [{"concurrency": 1, "wall_s": 40.0, "completion_tokens": 1000, "latency_s": [2.5] * 16},
        {"concurrency": 2, "wall_s": 25.0, "completion_tokens": 1000, "latency_s": [3.0] * 15 + [3.2]},
        {"concurrency": 4, "wall_s": 20.0, "completion_tokens": 1000, "latency_s": [4.0] * 15 + [9.0]},
        {"concurrency": 8, "wall_s": 20.0, "completion_tokens": 1000, "latency_s": [8.0] * 16}]


def test_best_concurrency(impl):
    assert impl.best_concurrency(RUNS) == 4                       # 50 tok/s, tie with 8: the lower
    assert impl.best_concurrency(RUNS, max_p95_s=5.0) == 2         # c=4's p95 is 9.0 (index ceil(15.2)-1 = 15)
    assert impl.best_concurrency(RUNS, max_p95_s=1.0) is None
