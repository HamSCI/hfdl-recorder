"""Frame-to-row mapping for the HFDL propagation probe."""
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from hfdl_recorder.probe.rows import (
    DETECTOR_VERSION, FRAME_COLUMNS, HEARD_COLUMNS, SCHEMA_VERSION, frame_row, heard_rows,
    pos_time_iso)

FIXTURE = Path(__file__).parent / "fixtures" / "dumphfdl" / "probe-sample.jsonl"
KW = dict(band="20m", reporter_id="AC0G-B4")


def _lines():
    return [json.loads(x) for x in FIXTURE.read_text().splitlines() if x.strip()]


def _kind(name):
    for obj in _lines():
        h = obj["hfdl"]
        l = h.get("lpdu") or {}
        n = (l.get("hfnpdu") or {}).get("type", {}).get("name")
        if name == "squitter" and "spdu" in h:
            return obj
        if name == "g2a" and l.get("src", {}).get("type") == "Ground station":
            return obj
        if name == "enveloped" and n == "Enveloped data":
            return obj
        if name == "freq" and n == "Frequency data":
            return obj
        if name == "perf_unknown" and n == "Performance data" and l["hfnpdu"]["pos"]["lat"] == 180.0:
            return obj
        if name == "perf" and n == "Performance data" and l["hfnpdu"]["pos"]["lat"] != 180.0:
            return obj
    raise KeyError(name)


def test_squitter_row():
    r = frame_row(_kind("squitter"), **KW)
    assert r["direction"] == "squitter" and r["gs_id"] == 1
    assert r["freq_hz"] == 13276000.0 and r["pdu_type"] == "squitter"
    assert r["ac_icao"] == "" and r["lat"] is None
    assert r["time"] == "2026-11-29T00:03:00.302603Z"
    assert r["detector_version"] == DETECTOR_VERSION == "hfdl-probe-1"
    assert r["schema_version"] == SCHEMA_VERSION == 1
    assert r["reporter_id"] == "AC0G-B4" and r["band"] == "20m"


def test_ground_to_air_row():
    r = frame_row(_kind("g2a"), **KW)
    assert r["direction"] == "ground_to_air" and r["gs_id"] == 1
    assert r["ac_icao"] == "C01729"


def test_air_without_position():
    r = frame_row(_kind("enveloped"), **KW)
    assert r["direction"] == "air_to_ground" and r["gs_id"] == 1
    assert r["ac_icao"] == "A835C5" and r["lat"] is None
    assert r["pdu_type"] == "Enveloped data"


def test_frequency_data_position():
    r = frame_row(_kind("freq"), **KW)
    assert r["lat"] == 20.954744 and r["lon"] == -13.378283
    assert r["gs_id"] == 6 and r["ac_icao"] == "0201A4"
    assert r["time"] == "2026-11-29T00:02:50.302515Z"
    assert r["pos_time"] == "2026-11-29T00:02:44.000000Z"


def test_performance_position_with_time():
    r = frame_row(_kind("perf"), **KW)
    assert r["lat"] == 32.667222 and r["pos_time"].startswith("2026-11-29T00:08:32")


def test_performance_unknown_position():
    r = frame_row(_kind("perf_unknown"), **KW)
    assert r is not None
    assert r["lat"] is None and r["lon"] is None and r["pos_time"] is None
    assert r["ac_icao"] == ""


def test_no_message_content():
    for obj in _lines():
        r = frame_row(obj, **KW)
        assert set(r) == set(FRAME_COLUMNS)
        for k in r:
            assert not any(w in k for w in ("flight", "reg", "acars", "message"))
        assert "RAM501" not in json.dumps(r) and "UP0038" not in json.dumps(r)


def test_heard_rows_from_frequency_data():
    obj = _kind("freq")
    fd = obj["hfdl"]["lpdu"]["hfnpdu"]["freq_data"]
    rows = heard_rows(obj, reporter_id="AC0G-B4")
    assert len(rows) == sum(len(e["listening_on_freqs"]) for e in fd)
    assert sum(r["heard"] for r in rows) == sum(len(e["heard_on_freqs"]) for e in fd)
    for r in rows:
        assert set(r) == set(HEARD_COLUMNS)
        assert r["lat"] == 20.954744 and r["lon"] == -13.378283
        assert r["report_freq_hz"] == 13270000.0 and r["ac_icao"] == "0201A4"
        assert r["time"] == "2026-11-29T00:02:50.302515Z"
    assert any(r["gs_id"] == 6 and r["freq_hz"] == 13270000.0 and r["heard"] == 1 for r in rows)
    assert any(r["gs_id"] == 6 and r["freq_hz"] == 21949000.0 and r["heard"] == 0 for r in rows)
    assert any(r["gs_id"] == 3 and r["freq_hz"] == 8977000.0 and r["heard"] == 1 for r in rows)


def test_heard_rows_unusable_position_still_returns():
    obj = _kind("freq")
    obj["hfdl"]["lpdu"]["hfnpdu"]["pos"] = {"lat": 180.0, "lon": 180.0}
    rows = heard_rows(obj, reporter_id="AC0G-B4")
    assert rows and all(r["lat"] is None and r["pos_time"] is None for r in rows)


def test_heard_rows_need_icao_and_type():
    assert heard_rows(_kind("perf_unknown"), reporter_id="x") == []
    assert heard_rows(_kind("squitter"), reporter_id="x") == []
    obj = copy.deepcopy(_kind("freq"))
    del obj["hfdl"]["lpdu"]["ac_info"]
    assert heard_rows(obj, reporter_id="x") == []


def test_pos_time_previous_day():
    t = datetime(2026, 11, 30, 0, 0, 5, tzinfo=timezone.utc).timestamp()
    assert pos_time_iso(t, {"hour": 23, "min": 59, "sec": 58}) == "2026-11-29T23:59:58.000000Z"


def test_pos_time_bad():
    assert pos_time_iso(0.0, {"hour": 25, "min": 0, "sec": 0}) is None
    assert pos_time_iso(0.0, None) is None


def test_err_frames_give_nothing():
    for kind in ("freq", "squitter"):
        obj = copy.deepcopy(_kind(kind))
        h = obj["hfdl"]
        (h.get("lpdu") or h["spdu"])["err"] = True
        assert frame_row(obj, **KW) is None
        assert heard_rows(obj, reporter_id="x") == []
    obj = copy.deepcopy(_kind("freq"))
    obj["hfdl"]["lpdu"]["hfnpdu"]["err"] = True
    assert frame_row(obj, **KW) is None and heard_rows(obj, reporter_id="x") == []


def test_bad_input():
    assert frame_row({}, **KW) is None
    assert frame_row({"hfdl": "x"}, **KW) is None
    assert frame_row({"hfdl": {"t": {"sec": 1, "usec": 0}, "lpdu": "x"}}, **KW) is None
    assert heard_rows({}, reporter_id="x") == []
    assert heard_rows({"hfdl": "x"}, reporter_id="x") == []
