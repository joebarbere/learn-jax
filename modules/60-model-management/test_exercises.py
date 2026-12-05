import math

import pytest

# ---------------------------------------------------------------- select_files
FILES = ["README.md", "LICENSE", "mmproj-BF16.gguf", "UD-Q4_K_XL/m-00001-of-00002.gguf",
         "UD-Q4_K_XL/m-00002-of-00002.gguf", "UD-Q6_K/m-00001-of-00002.gguf", "engram/t-Q8_0.gguf_file",
         "engram/README.md"]


def test_select_files_include_exclude(impl):
    got = impl.select_files(FILES, include=["UD-Q4_K_XL/*", "engram/*Q8_0*"], exclude=["*-00002-of-00002.gguf"])
    assert got == ["UD-Q4_K_XL/m-00001-of-00002.gguf", "engram/t-Q8_0.gguf_file"]


def test_select_files_defaults_and_star_crosses_dirs(impl):
    assert impl.select_files(FILES) == FILES
    assert impl.select_files(FILES, include=["*README.md"]) == ["README.md", "engram/README.md"]
    assert impl.select_files(FILES, exclude=["*"]) == []


# ---------------------------------------------------------------- cache_usage
def test_cache_usage_counts_each_blob_once(impl):
    E = [{"repo": "a", "revision": "r1", "name": "w.safetensors", "blob": "b1", "size": 100},
         {"repo": "a", "revision": "r2", "name": "w.safetensors", "blob": "b1", "size": 100},
         {"repo": "a", "revision": "r2", "name": "config.json", "blob": "b2", "size": 5},
         {"repo": "c", "revision": "main", "name": "tok.json", "blob": "b3", "size": 7}]
    assert impl.cache_usage(E) == {"total": 112, "apparent": 212, "repos": {"a": 105, "c": 7}}
    assert impl.cache_usage([]) == {"total": 0, "apparent": 0, "repos": {}}


# ---------------------------------------------------------------- gguf_sets
def test_gguf_sets(impl):
    P = ["q/m-00002-of-00002.gguf", "q/m-00001-of-00002.gguf", "small.gguf", "x/big-00001-of-00003.gguf",
         "x/big-00003-of-00003.gguf"]
    s = impl.gguf_sets(P)
    assert s["q/m"] == {"files": ["q/m-00001-of-00002.gguf", "q/m-00002-of-00002.gguf"], "parts": 2, "complete": True}
    assert s["small.gguf"] == {"files": ["small.gguf"], "parts": 1, "complete": True}
    assert s["x/big"]["parts"] == 3 and s["x/big"]["complete"] is False
    assert set(s) == {"q/m", "small.gguf", "x/big"}


# ---------------------------------------------------------------- pick_quant
OPTS = [("UD-IQ2_M", 2.7, 11.6), ("UD-Q3_K_XL", 3.6, 15.2), ("UD-Q4_K_XL", 4.6, 19.8), ("Q4_K_S", 4.6, 19.5),
        ("Q8_0", 8.5, 36.5)]


def test_pick_quant(impl):
    assert impl.pick_quant(OPTS, 24, 4) == "Q4_K_S"               # 4.6 bits both: the smaller file
    assert impl.pick_quant(OPTS, 16, 1.5) == "UD-IQ2_M"
    assert impl.pick_quant(OPTS, 16, 5) is None
    assert impl.pick_quant(OPTS, 40, 3.5) == "Q8_0"                # exactly fits


# ---------------------------------------------------------------- parse_metrics
TEXT = """# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 4264
llamacpp:tokens_predicted_seconds_total 12.5

llamacpp:requests_processing 0 1733412345000
http_requests_total{method="post",code="200"} 1027
llamacpp:kv_cache_usage_ratio NaN
up +Inf
"""


def test_parse_metrics(impl):
    m = impl.parse_metrics(TEXT)
    assert m["llamacpp:prompt_tokens_total"] == 4264.0
    assert m["llamacpp:tokens_predicted_seconds_total"] == pytest.approx(12.5)
    assert m["llamacpp:requests_processing"] == 0.0
    assert m['http_requests_total{method="post",code="200"}'] == 1027.0
    assert math.isnan(m["llamacpp:kv_cache_usage_ratio"]) and m["up"] == math.inf
    assert len(m) == 6
