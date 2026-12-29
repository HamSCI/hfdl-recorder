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


# --- F16 fallback: a radiod built without float16 sends nothing for F16 ---

from hfdl_recorder.core.radiod import F16_NO_SAMPLES_FALLBACK_SEC, f16_fallback_due


def test_fallback_when_f16_and_no_band_has_a_sample_after_the_grace():
    assert f16_fallback_due(Encoding.F16LE, 100.0, 100.0 + F16_NO_SAMPLES_FALLBACK_SEC, [0.0, 0.0, 0.0])


def test_no_fallback_inside_the_grace():
    assert not f16_fallback_due(Encoding.F16LE, 100.0, 100.0 + F16_NO_SAMPLES_FALLBACK_SEC - 1, [0.0, 0.0])


def test_no_fallback_once_any_band_has_a_sample():
    assert not f16_fallback_due(Encoding.F16LE, 100.0, 1000.0, [0.0, 512.3, 0.0])


def test_no_fallback_when_already_f32():
    assert not f16_fallback_due(Encoding.F32LE, 100.0, 1000.0, [0.0, 0.0])


def test_no_fallback_with_no_band_provisioned():
    assert not f16_fallback_due(Encoding.F16LE, 100.0, 1000.0, [])


class _Pipe:
    def __init__(self, mono, granted=None):
        self.last_sample_mono = mono
        self.granted_encoding = granted



def test_daemon_stops_and_marks_reexec_when_f16_is_silent(monkeypatch, caplog):
    import threading
    from hfdl_recorder.core import daemon as d
    cls = next(v for k, v in vars(d).items() if isinstance(v, type) and hasattr(v, "_check_f16_fallback"))
    obj = cls.__new__(cls)
    obj._reexec_f32 = False
    obj._running = True
    obj._stop_event = threading.Event()
    obj._bands_started_mono = 10.0
    obj._pipelines = [_Pipe(0.0), _Pipe(0.0)]
    monkeypatch.setattr(d, "HFDL_ENCODING", Encoding.F16LE)
    monkeypatch.setattr(d.time, "monotonic", lambda: 10.0 + F16_NO_SAMPLES_FALLBACK_SEC + 1)
    obj._check_f16_fallback()
    assert obj._reexec_f32 and not obj._running and obj._stop_event.is_set()
    assert "HFDL_IQ_ENCODING=f32" in caplog.text


def test_daemon_keeps_running_when_a_band_has_samples(monkeypatch):
    import threading
    from hfdl_recorder.core import daemon as d
    cls = next(v for k, v in vars(d).items() if isinstance(v, type) and hasattr(v, "_check_f16_fallback"))
    obj = cls.__new__(cls)
    obj._reexec_f32 = False
    obj._running = True
    obj._stop_event = threading.Event()
    obj._bands_started_mono = 10.0
    obj._pipelines = [_Pipe(0.0), _Pipe(55.0)]
    monkeypatch.setattr(d, "HFDL_ENCODING", Encoding.F16LE)
    monkeypatch.setattr(d.time, "monotonic", lambda: 10.0 + F16_NO_SAMPLES_FALLBACK_SEC + 1)
    obj._check_f16_fallback()
    assert not obj._reexec_f32 and obj._running


def test_f16_refused():
    from hfdl_recorder.core.radiod import f16_refused
    assert f16_refused(Encoding.F16LE, [Encoding.F16LE, Encoding.S16BE])
    assert not f16_refused(Encoding.F16LE, [Encoding.F16LE, None])
    assert not f16_refused(Encoding.F32LE, [Encoding.S16BE])


def test_daemon_falls_back_at_once_when_radiod_refuses_f16(monkeypatch, caplog):
    """Samples arrive, as S16, so the no-samples test never fires."""
    import threading
    from hfdl_recorder.core import daemon as d
    obj = d.HfdlRecorder.__new__(d.HfdlRecorder)
    obj._reexec_f32 = False
    obj._running = True
    obj._stop_event = threading.Event()
    obj._bands_started_mono = 10.0
    obj._pipelines = [_Pipe(10.5, Encoding.S16BE)]
    monkeypatch.setattr(d, "HFDL_ENCODING", Encoding.F16LE)
    monkeypatch.setattr(d.time, "monotonic", lambda: 11.0)
    obj._check_f16_fallback()
    assert obj._reexec_f32 and not obj._running and obj._stop_event.is_set()


def test_pipeline_notes_the_granted_encoding():
    from types import SimpleNamespace
    from hfdl_recorder.core.band_pipeline import BandPipeline
    p = BandPipeline.__new__(BandPipeline)
    p._granted_encoding = None
    p._note_channel_freq(SimpleNamespace(encoding=0, frequency=None))
    assert p.granted_encoding is None
    p._note_channel_freq(SimpleNamespace(encoding=Encoding.S16BE, frequency=None))
    assert p.granted_encoding == Encoding.S16BE


def test_exec_with_f32_sets_the_env_and_reexecs(monkeypatch):
    from hfdl_recorder.core import daemon as d
    cls = next(v for k, v in vars(d).items() if isinstance(v, type) and hasattr(v, "_exec_with_f32"))
    seen = {}
    monkeypatch.setattr(d.os, "execve", lambda path, argv, env: seen.update(path=path, argv=argv, env=env))
    monkeypatch.setattr(d.sys, "orig_argv", ["/usr/bin/python3", "-m", "hfdl_recorder", "daemon"], raising=False)
    cls._exec_with_f32(cls.__new__(cls))
    assert seen["env"]["HFDL_IQ_ENCODING"] == "f32"
    assert seen["argv"][1:] == ["-m", "hfdl_recorder", "daemon"]
