"""The IQ encoding hfdl-recorder asks radiod for (core/radiod.py).

F32 by default.  HFDL_IQ_ENCODING=f16 asks for half-precision IQ: half the
bytes, so half the RTP packets the receive thread handles (py-spy on AC0G-B4,
2026-12-24: the kernel receive call alone took 42 % of that thread).
ka9q-python decodes F16 IQ to complex64 (stream.py _decode_to_float32), so
dumphfdl still gets CF32."""
import pytest
from ka9q.types import Encoding

from hfdl_recorder.core.radiod import iq_encoding_from_env


def test_default_is_f32():
    assert iq_encoding_from_env({}) == Encoding.F32LE


@pytest.mark.parametrize("value", ["f16", "F16", " f16 "])
def test_f16_on_request(value):
    assert iq_encoding_from_env({"HFDL_IQ_ENCODING": value}) == Encoding.F16LE


@pytest.mark.parametrize("value", ["f32", ""])
def test_f32_spelled_out_or_empty(value):
    assert iq_encoding_from_env({"HFDL_IQ_ENCODING": value}) == Encoding.F32LE


def test_an_unknown_value_falls_back_to_f32_and_says_so(caplog):
    assert iq_encoding_from_env({"HFDL_IQ_ENCODING": "s16"}) == Encoding.F32LE
    assert "HFDL_IQ_ENCODING" in caplog.text
