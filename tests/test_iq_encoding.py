"""The IQ encoding hfdl-recorder asks radiod for (core/radiod.py).

F16 by default since v3.101.  HFDL_IQ_ENCODING=f32 asks for single-precision
IQ.  F16 halves the bytes, so half the RTP packets the receive thread handles (py-spy on AC0G-B4,
2026-12-24: the kernel receive call alone took 42 % of that thread).
ka9q-python decodes F16 IQ to complex64 (stream.py _decode_to_float32), so
dumphfdl still gets CF32."""
import pytest
from ka9q.types import Encoding

from hfdl_recorder.core.radiod import iq_encoding_from_env


def test_default_is_f16():
    assert iq_encoding_from_env({}) == Encoding.F16LE


@pytest.mark.parametrize("value", ["f16", ""])
def test_f16_spelled_out_or_empty(value):
    assert iq_encoding_from_env({"HFDL_IQ_ENCODING": value}) == Encoding.F16LE


@pytest.mark.parametrize("value", ["f32", "F32", " f32 "])
def test_f32_on_request(value):
    assert iq_encoding_from_env({"HFDL_IQ_ENCODING": value}) == Encoding.F32LE


def test_an_unknown_value_falls_back_to_f16_and_says_so(caplog):
    assert iq_encoding_from_env({"HFDL_IQ_ENCODING": "s16"}) == Encoding.F16LE
    assert "HFDL_IQ_ENCODING" in caplog.text
