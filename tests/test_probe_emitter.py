"""ProbeEmitter, the tailer hooks, the config default, the daemon wiring and the pipelines."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from hfdl_recorder.probe.emitter import ProbeEmitter
from hfdl_recorder.probe.rows import FRAME_COLUMNS, LISTEN_COLUMNS
from hfdl_recorder.timing.sigmondb_rows import utc_iso

FIXTURE = Path(__file__).parent / "fixtures" / "dumphfdl" / "probe-sample.jsonl"
LINES = [ln for ln in FIXTURE.read_text().splitlines() if ln.strip()]


class FakeWriter:
    def __init__(self, table, kwargs, log, noop=False):
        self.table, self.kwargs, self.is_noop = table, kwargs, noop
        self.log = log
        self.flushed = 0
        self.closed = False

    def insert(self, rows):
        self.log.setdefault(self.table, []).extend(rows)

    def flush(self):
        self.flushed += 1

    def close(self):
        self.closed = True


class Factory:
    def __init__(self, noop=False):
        self.calls, self.rows, self.writers, self.noop = [], {}, {}, noop

    def __call__(self, **kw):
        self.calls.append(kw)
        w = FakeWriter(kw["table"], kw, self.rows, self.noop)
        self.writers[kw["table"]] = w
        return w


def test_writers_named_for_sigmondb():
    f = Factory()
    ProbeEmitter("R1", writer_factory=f).on_line("HFDL13", LINES[0])
    kw = f.calls[0]
    assert kw["table"] == "hfdl_frame"
    assert kw["mode"] == "sigmondb" and kw["producer"] == "hfdl-recorder"
    assert kw["schema_version"] == 1


def test_fixture_lines():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f, clock=lambda: 1200.5)
    for ln in LINES:
        em.on_line("HFDL13", ln)
    assert len(f.rows["hfdl_frame"]) == 6
    assert all(set(r) == set(FRAME_COLUMNS) for r in f.rows["hfdl_frame"])
    # The Frequency data line lists 42 frequencies; the fixture holds 4 aircraft frames.
    assert len(f.rows["hfdl_heard"]) == 42
    assert em.counts["frames"] == 6 and em.counts["squitters"] == 1
    assert em.counts["aircraft_frames"] == 4
    em.tick("HFDL13", 1200.5)
    em.tick("HFDL13", 1800.5)
    assert f.rows["hfdl_listen"][0]["aircraft_frames"] == 4


def test_bad_line_counted():
    em = ProbeEmitter("R1", writer_factory=Factory())
    em.on_line("HFDL13", "{not json")
    assert em.counts["bad_lines"] == 1


def _ticks_and_frames(em):
    em.tick("HFDL13", 1200.5)
    em.on_line("HFDL13", LINES[5])        # squitter
    em.on_line("HFDL13", LINES[0])        # aircraft frame
    em.tick("HFDL13", 1799.5)


def test_listen_span_closes():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)
    _ticks_and_frames(em)
    assert "hfdl_listen" not in f.rows
    em.tick("HFDL13", 1800.2)
    (row,) = f.rows["hfdl_listen"]
    assert set(row) == set(LISTEN_COLUMNS)
    assert row["time"] == utc_iso(1200)
    assert row["band"] == "HFDL13" and row["reporter_id"] == "R1"
    assert row["span_s"] == 600 and row["covered_s"] == 600.0
    assert row["frames"] == 2 and row["squitters"] == 1 and row["aircraft_frames"] == 1


def test_covered_never_negative_when_clock_steps_back():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)
    em.tick("HFDL13", 1500.0)
    em.tick("HFDL13", 1300.0)
    em.tick("HFDL13", 1800.5)
    assert f.rows["hfdl_listen"][0]["covered_s"] == 0.0


def _with_t(line, sec, usec=0):
    obj = json.loads(line)
    obj["hfdl"]["t"] = {"sec": sec, "usec": usec}
    return json.dumps(obj)


def test_lpdu_seq_counts_messages_of_one_burst():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)
    em.on_line("HFDL13", LINES[0])
    em.on_line("HFDL13", LINES[0])
    em.on_line("HFDL13", LINES[0])
    assert [r["lpdu_seq"] for r in f.rows["hfdl_frame"]] == [0, 1, 2]


def test_lpdu_seq_resets_on_new_time_and_is_per_band():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)
    em.on_line("HFDL13", LINES[0])
    em.on_line("HFDL13", LINES[0])
    em.on_line("HFDL8", LINES[0])                       # another band keeps its own counter
    em.on_line("HFDL13", _with_t(LINES[0], 1795910999))  # new time resets
    em.on_line("HFDL13", _with_t(LINES[0], 1795910999))
    rows = f.rows["hfdl_frame"]
    assert [(r["band"], r["lpdu_seq"]) for r in rows] == [
        ("HFDL13", 0), ("HFDL13", 1), ("HFDL8", 0), ("HFDL13", 0), ("HFDL13", 1)]


def test_lpdu_seq_caps_at_255():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)
    for _ in range(260):
        em.on_line("HFDL13", LINES[0])
    seqs = [r["lpdu_seq"] for r in f.rows["hfdl_frame"]]
    assert seqs[255] == 255 and seqs[-1] == 255 and max(seqs) == 255


def test_listen_counts_do_not_depend_on_row_mapper():
    # An errored frame yields no hfdl_frame row but still counts as heard.
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)
    obj = json.loads(LINES[5])
    obj["hfdl"]["spdu"]["err"] = True
    em.tick("HFDL13", 10.0)
    em.on_line("HFDL13", json.dumps(obj))
    em.tick("HFDL13", 700.0)
    assert "hfdl_frame" not in f.rows
    assert f.rows["hfdl_listen"][0]["frames"] == 1
    assert f.rows["hfdl_listen"][0]["squitters"] == 1


def test_listen_span_with_no_frames():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)
    em.tick("HFDL13", 1200.5)
    em.tick("HFDL13", 1300.5)
    em.tick("HFDL13", 1800.5)
    (row,) = f.rows["hfdl_listen"]
    assert row["frames"] == row["squitters"] == row["aircraft_frames"] == 0
    assert row["covered_s"] == 101.0


def test_close_writes_no_partial_span():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)
    em.tick("HFDL13", 1200.5)
    em.close()
    assert "hfdl_listen" not in f.rows
    assert all(w.closed for w in f.writers.values())


def test_noop_writer(caplog):
    f = Factory(noop=True)
    em = ProbeEmitter("R1", writer_factory=f)
    with caplog.at_level(logging.WARNING):
        for ln in LINES:
            em.on_line("HFDL13", ln)
    assert f.rows == {}
    warned = [r for r in caplog.records if r.levelno == logging.WARNING
              and "hfdl_frame" in r.getMessage()]
    assert len(warned) == 1


def test_threads():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)

    def feed(band):
        for _ in range(1000):
            em.on_line(band, LINES[0])
    ts = [threading.Thread(target=feed, args=(b,)) for b in ("HFDL13", "HFDL8")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(f.rows["hfdl_frame"]) == 2000


def test_flush_flushes_writers():
    f = Factory()
    em = ProbeEmitter("R1", writer_factory=f)
    em.on_line("HFDL13", LINES[0])
    em.flush()
    assert f.writers["hfdl_frame"].flushed == 1


# ── ChTailer hooks ──

def test_on_line_and_on_tick(tmp_path):
    from hfdl_recorder.core.ch_tailer import ChTailer
    p = tmp_path / "b.json"
    p.write_text("")
    lines, ticks = [], []
    t = ChTailer(json_path=p, band_name="HFDL13", radiod_id="x", stage_spots=False,
                 on_line=lambda b, ln: lines.append((b, ln)),
                 on_tick=lambda b, now: ticks.append((b, now)))
    t._poll_once()
    assert ticks and not lines
    with open(p, "a") as fh:
        fh.write('{"a":1}\n{"b":2}\n{"c"')
    t._poll_once()
    assert [ln for _b, ln in lines] == ['{"a":1}', '{"b":2}']
    n = len(ticks)
    t._poll_once()                       # no growth
    assert len(lines) == 2 and len(ticks) == n + 1


def test_missing_file_gives_no_tick(tmp_path):
    from hfdl_recorder.core.ch_tailer import ChTailer
    ticks = []
    t = ChTailer(json_path=tmp_path / "absent.json", band_name="HFDL13", radiod_id="x",
                 stage_spots=False, on_line=lambda b, ln: None,
                 on_tick=lambda b, now: ticks.append(now))
    t._poll_once()
    assert ticks == []


def test_tailer_start_runs_for_on_line_only(tmp_path):
    from hfdl_recorder.core.ch_tailer import ChTailer
    t = ChTailer(json_path=tmp_path / "b.json", band_name="HFDL13", radiod_id="x",
                 stage_spots=False, on_line=lambda b, ln: None)
    t.start()
    try:
        assert t.is_active
    finally:
        t.stop()


# ── config, daemon, deploy ──

def test_config_default_probe_disabled():
    from hfdl_recorder.config import load_config
    cfg = load_config(Path(__file__).parent / "fixtures" / "test-config.toml")
    assert cfg["propagation_probe"]["enabled"] is False


def test_config_probe_can_be_enabled(tmp_path):
    from hfdl_recorder.config import load_config
    base = (Path(__file__).parent / "fixtures" / "test-config.toml").read_text()
    p = tmp_path / "c.toml"
    p.write_text(base + "\n[propagation_probe]\nenabled = true\n")
    assert load_config(p)["propagation_probe"]["enabled"] is True


def test_config_probe_not_a_table(tmp_path):
    import pytest
    from hfdl_recorder.config import load_config
    base = (Path(__file__).parent / "fixtures" / "test-config.toml").read_text()
    p = tmp_path / "c.toml"
    p.write_text('propagation_probe = "yes"\n' + base)
    with pytest.raises(ValueError, match="propagation_probe"):
        load_config(p)


def test_daemon_builds_tailers_for_probe_alone(tmp_path, monkeypatch):
    from hfdl_recorder.bands import HFDL_BANDS
    from hfdl_recorder.core import daemon as daemon_mod
    from hfdl_recorder.core.band_pipeline import BandPipeline
    built = []

    class _Spy:
        def __init__(self, **kw):
            built.append(kw)

        def start(self):
            pass

    class _Em:
        def __init__(self, *a, **k):
            self.on_line = lambda b, ln: None
            self.tick = lambda b, n: None
            self.closed = False

        def flush(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setattr(daemon_mod, "ChTailer", _Spy)
    monkeypatch.setattr(daemon_mod, "ProbeEmitter", _Em)
    cfg = {"station": {"station_id": "T"},
           "paths": {"spool_dir": str(tmp_path), "log_dir": str(tmp_path)},
           "sinks": {}, "processing": {"radiod_lifetime_frames": 0},
           "timing_squitters": {"enabled": False},
           "propagation_probe": {"enabled": True}}
    rec = daemon_mod.HfdlRecorder(cfg, {"status": "x.local"})
    rec._pipelines.append(BandPipeline(band=HFDL_BANDS["HFDL13"], radiod_id="x.local",
                                       config=rec._config))
    rec._start_ch_tailers()
    assert len(built) == 1
    assert built[0]["on_line"] is not None and built[0]["on_tick"] is not None
    assert built[0]["on_squitter"] is None
    rec._shutdown()
    assert rec._probe.closed


def test_deploy_probe_pipelines():
    import tomllib
    root = Path(__file__).resolve().parent.parent
    with open(root / "deploy.toml", "rb") as fh:
        pipes = {p["name"]: p for p in tomllib.load(fh)["hs_uploader"]["pipeline"]}
    for t in ("frame", "heard", "listen"):
        p = pipes[f"hfdl-sigmondb-{t}"]
        assert p["requires_features"] == ["sigmondb-tar", "sigmondb-hfdl-probe"]
        assert p["source"]["table"] == f"hfdl_{t}"
        assert p["source"]["database"] == "sigmondb"
        assert p["source"]["producer"] == "hfdl-recorder"
        tr = p["transport"]
        assert tr["name"] == f"wsprdaemon-tar-sftp:sigmondb-hfdl_{t}"
        assert tr["primary_table_name"] == f"sigmondb.hfdl_{t}"
        assert tr["tar_tag"] == f"chirp-hfdl-{t}"
