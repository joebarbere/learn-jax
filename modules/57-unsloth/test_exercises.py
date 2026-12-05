import pytest

T = {"a.weight": {"ne": [32, 4], "type": "Q8_0", "nbytes": 4 * 34},       # 128 weights at 8.5 bits
     "b.weight": {"ne": [256, 2], "type": "Q4_K", "nbytes": 2 * 144},     # 512 at 4.5
     "c.weight": {"ne": [10], "type": "F32", "nbytes": 40}}               # 10 at 32


def test_bits_per_weight(impl):
    assert impl.bits_per_weight(T, lambda n: n == "a.weight") == pytest.approx(8.5)
    assert impl.bits_per_weight(T, lambda n: n == "b.weight") == pytest.approx(4.5)
    assert impl.bits_per_weight(T) == pytest.approx(8 * (136 + 288 + 40) / 650)
    assert impl.bits_per_weight(T, lambda n: False) == 0.0


def test_type_shares(impl):
    s = impl.type_shares(T, lambda n: "big" if n != "c.weight" else "small")
    assert s["big"] == pytest.approx({"Q8_0": 128 / 640, "Q4_K": 512 / 640})
    assert s["small"] == {"F32": 1.0}
    assert all(sum(v.values()) == pytest.approx(1.0) for v in s.values())


def test_qlora_static_gib(impl):
    assert impl.qlora_static_gib(2**30, 8, 0) == pytest.approx(1.0)
    assert impl.qlora_static_gib(0, 4, 2**26) == pytest.approx(1.0)        # 16 bytes per LoRA weight
    assert impl.qlora_static_gib(9e9, 4.25, 4e7) == pytest.approx((9e9 * 4.25 / 8 + 4e7 * 16) / 2**30)
