import pytest


def test_kv_cache_bytes(impl):
    assert impl.kv_cache_bytes(1, 1, 1, 1, 2) == 4                           # one key + one value, 2 bytes each
    assert impl.kv_cache_bytes(32768, 10, 2, 256, 2) == 32768 * 20480         # Qwen4: 20 KiB per token
    assert impl.kv_cache_bytes(0, 10, 2, 256, 2) == 0


def test_vram_estimate(impl):
    assert impl.vram_estimate(2.5, 0.5, 41, 41, 0.6, 1.9) == pytest.approx(5.0)   # no experts on the GPU
    assert impl.vram_estimate(2.5, 0.5, 41, 29, 0.6, 1.9) == pytest.approx(11.0)  # 12 layers' worth
    assert impl.vram_estimate(2.5, 0.5, 41, 0, 0.0, 0.0) == pytest.approx(23.0)
    assert impl.vram_estimate(2.5, 0.5, 41, 99, 0.0, 0.0) == pytest.approx(2.5)   # clamped
    assert impl.vram_estimate(2.5, 0.5, 41, -3, 0.0, 0.0) == pytest.approx(23.0)


def test_pick_n_cpu_moe(impl):
    assert impl.pick_n_cpu_moe(11.0, 2.5, 0.5, 41, 0.6, 1.9) == 29
    assert impl.pick_n_cpu_moe(10.99, 2.5, 0.5, 41, 0.6, 1.9) == 30
    assert impl.pick_n_cpu_moe(100.0, 2.5, 0.5, 41, 0.6, 1.9) == 0              # everything fits
    assert impl.pick_n_cpu_moe(4.0, 2.5, 0.5, 41, 0.6, 1.9) is None              # not even the shared part


def test_expected_tokens_per_pass(impl):
    assert impl.expected_tokens_per_pass(0.0, 2) == pytest.approx(1.0)           # drafts never land
    assert impl.expected_tokens_per_pass(1.0, 2) == pytest.approx(3.0)
    assert impl.expected_tokens_per_pass(0.5, 2) == pytest.approx(1.75)
    assert impl.expected_tokens_per_pass(0.5, 1) == pytest.approx(1.5)
    assert impl.expected_tokens_per_pass(0.9, 4) > impl.expected_tokens_per_pass(0.9, 2)
