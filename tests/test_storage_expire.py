"""`hfdl-recorder storage expire` (sigmond CLIENT-CONTRACT 17.7, Expiry).

The squitter batch writes one local `squitter_timing` row per window into
sigmond's shared sink (pending_uploads).  Local rows never upload, so only
this verb removes them.  It must delete hfdl-recorder's own local
squitter_timing rows older than the retention, and nothing else.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from hfdl_recorder import storage_expire as se

TARGET = "hfdl.squitter_timing"
NOW = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)

# The writer's own schema (sigmond hamsci_sink _QUEUE_DDL + producer index).
DDL = """
CREATE TABLE pending_uploads (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    target_db       TEXT NOT NULL,
    target_table    TEXT NOT NULL,
    schema_version  INTEGER NOT NULL DEFAULT 0,
    payload_json    TEXT NOT NULL,
    queued_at       TEXT NOT NULL,
    producer        TEXT NOT NULL DEFAULT '',
    local           INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_pending_uploads_producer
    ON pending_uploads (target_db, target_table, producer, id);
"""

FAKE_KIT = SimpleNamespace(drop_to_owner=lambda path: None)

ABSENT = frozenset({"sigmondb-tar"})
PRESENT = frozenset({"sigmondb-tar", "sigmondb-hfdl-squitter"})


def _probe(features, cause="", asked=None):
    from hfdl_recorder.uploader_features import FeatureProbe

    def probe():
        if asked is not None:
            asked.append(1)
        return FeatureProbe(features, cause)
    return probe


def _queued(days_ago: float) -> str:
    # What the writer stores: datetime.now(timezone.utc).isoformat()
    return (NOW - timedelta(days=days_ago)).isoformat()


def _sink(tmp_path: Path, rows) -> Path:
    db = tmp_path / "sink.db"
    con = sqlite3.connect(db)
    con.executescript(DDL)
    con.executemany(
        "INSERT INTO pending_uploads (target_db, target_table, schema_version, "
        "payload_json, queued_at, producer, local) VALUES (?, ?, 1, '{}', ?, ?, ?)",
        rows)
    con.commit()
    con.close()
    return db


def _own(days_ago: float):
    return ("hfdl", "squitter_timing", _queued(days_ago), "hfdl-recorder", 1)


def _left(db: Path):
    con = sqlite3.connect(db)
    try:
        return con.execute(
            "SELECT target_db, target_table, queued_at, producer, local "
            "FROM pending_uploads ORDER BY id").fetchall()
    finally:
        con.close()


def _expire(db, days=30, **kw):
    kw.setdefault("kit", FAKE_KIT)
    kw.setdefault("now", NOW.timestamp())
    kw.setdefault("pause_s", 0)
    kw.setdefault("features_probe", _probe(ABSENT))
    max_seconds = kw.pop("max_seconds", 600)
    return se.expire_target(TARGET, days, max_seconds, sink=str(db), **kw)


def test_default_retention_is_7_days():
    assert se.RETENTION_DAYS == 7


def test_constants_match_the_writer():
    from hfdl_recorder.contract import SQUITTER_SCHEMA
    from hfdl_recorder.timing import batch
    assert (se.TARGET_DB, se.TARGET_TABLE) == (batch.MODE, batch.TABLE)
    assert SQUITTER_SCHEMA == batch.SCHEMA_VERSION


def test_old_rows_go_new_rows_stay(tmp_path):
    db = _sink(tmp_path, [_own(45), _own(31), _own(29), _own(1), _own(0)])
    ans = _expire(db)
    assert ans["deleted"] == 2
    assert ans["complete"] is True and ans["refused"] is False
    assert ans["unit"] == "rows" and ans["target"] == TARGET and ans["days"] == 30
    assert [r[2] for r in _left(db)] == [_queued(29), _queued(1), _queued(0)]


def test_days_come_from_the_caller(tmp_path):
    db = _sink(tmp_path, [_own(10), _own(3)])
    assert _expire(db, days=5)["deleted"] == 1
    assert [r[2] for r in _left(db)] == [_queued(3)]


def test_other_producers_and_non_local_rows_stay(tmp_path):
    keep = [
        ("hfdl", "squitter_timing", _queued(90), "hfdl-recorder", 0),    # not local
        ("hfdl", "squitter_timing", _queued(90), "someone-else", 1),     # other producer
        ("hfdl", "squitter_timing", _queued(90), "", 1),                 # no producer
        ("sigmondb", "arrival", _queued(90), "hfdl-recorder", 0),        # shipping rows
        ("sigmondb", "capture", _queued(90), "hfdl-recorder", 1),        # other table
        ("timestd", "L2_tick_phase", _queued(90), "hf-timestd", 1),
        ("wspr", "spots", _queued(90), "wspr-recorder", 0),
    ]
    db = _sink(tmp_path, keep + [_own(90)])
    ans = _expire(db)
    assert ans["deleted"] == 1 and ans["complete"] is True
    assert _left(db) == keep


def test_rows_out_of_time_order_are_judged_one_by_one(tmp_path):
    db = _sink(tmp_path, [_own(1), _own(40), _own(2), _own(50)])
    assert _expire(db)["deleted"] == 2
    assert [r[2] for r in _left(db)] == [_queued(1), _queued(2)]


def test_a_queued_at_not_in_iso_form_never_goes(tmp_path):
    odd = ("hfdl", "squitter_timing", "1 Jan 2020", "hfdl-recorder", 1)
    db = _sink(tmp_path, [odd, _own(40)])
    assert _expire(db)["deleted"] == 1
    assert _left(db) == [odd]


def test_batches_are_bounded_and_a_deadline_answers_incomplete(tmp_path):
    db = _sink(tmp_path, [_own(40 + i) for i in range(10)] + [_own(1)])
    ticks = iter([0.0, 0.0, 99.0, 99.0, 99.0])     # one batch, then past the deadline
    ans = _expire(db, batch_rows=3, clock=lambda: next(ticks), max_seconds=10)
    assert ans["deleted"] == 3
    assert ans["complete"] is False and ans["reason"] == "deadline"
    # The next call goes on from there.
    ans = _expire(db, batch_rows=3)
    assert ans["deleted"] == 7 and ans["complete"] is True
    assert [r[2] for r in _left(db)] == [_queued(1)]


def test_every_delete_touches_at_most_batch_rows(tmp_path, monkeypatch):
    db = _sink(tmp_path, [_own(40 + i) for i in range(10)])
    sizes = []
    real = se._delete_batch

    def spy(con, *a, **k):
        n = real(con, *a, **k)
        sizes.append(n)
        return n
    monkeypatch.setattr(se, "_delete_batch", spy)
    ans = _expire(db, batch_rows=4)
    assert ans["deleted"] == 10 and ans["complete"] is True
    assert max(sizes) <= 4 and sum(sizes) == 10


def test_an_absent_sink_is_a_clean_no_op(tmp_path):
    ans = se.expire_target(TARGET, 30, 600, sink=str(tmp_path / "nope.db"),
                           kit=FAKE_KIT, now=NOW.timestamp())
    assert ans["deleted"] == 0 and ans["complete"] is True and ans["refused"] is False
    assert not (tmp_path / "nope.db").exists()      # never created


def test_no_sink_configured_is_a_clean_no_op():
    ans = se.expire_target(TARGET, 30, 600, sink=None, sink_finder=lambda: None,
                           kit=FAKE_KIT, now=NOW.timestamp())
    assert ans["deleted"] == 0 and ans["complete"] is True and ans["refused"] is False


def test_a_sink_without_the_queue_table_answers_no_such_table(tmp_path):
    db = tmp_path / "sink.db"
    sqlite3.connect(db).close()
    ans = _expire(db)
    assert ans == {**ans, "deleted": 0, "complete": True, "refused": False,
                   "reason": "no such table"}


def test_a_foreign_target_is_refused_and_nothing_goes(tmp_path):
    db = _sink(tmp_path, [_own(90)])
    ans = se.expire_target("timestd.L2_tick_phase", 30, 600, sink=str(db),
                           kit=FAKE_KIT, now=NOW.timestamp())
    assert ans["refused"] is True and ans["deleted"] == 0
    assert len(_left(db)) == 1


def test_days_below_one_are_refused(tmp_path):
    db = _sink(tmp_path, [_own(90)])
    ans = _expire(db, days=0)
    assert ans["refused"] is True and len(_left(db)) == 1


def test_without_the_kit_it_refuses(tmp_path):
    db = _sink(tmp_path, [_own(90)])
    ans = se.expire_target(TARGET, 30, 600, sink=str(db), kit=None,
                           kit_loader=lambda: None, now=NOW.timestamp())
    assert ans["refused"] is True and len(_left(db)) == 1


def test_it_drops_to_the_sink_owner_before_opening(tmp_path):
    db = _sink(tmp_path, [_own(90)])
    seen = []
    kit = SimpleNamespace(drop_to_owner=lambda p: seen.append(p))
    _expire(db, kit=kit)
    assert seen == [str(db)]


def test_a_refused_drop_deletes_nothing(tmp_path):
    db = _sink(tmp_path, [_own(90)])

    def refuse(path):
        raise ValueError("refusing to run as root on a root-owned file")
    ans = _expire(db, kit=SimpleNamespace(drop_to_owner=refuse))
    assert ans["refused"] is True and "root-owned" in ans["reason"]
    assert len(_left(db)) == 1


def test_a_locked_sink_answers_incomplete(tmp_path):
    db = _sink(tmp_path, [_own(90)])
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        ans = _expire(db, sleep=lambda s: None)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert ans["complete"] is False and ans["reason"] == "database locked"
    assert ans["refused"] is False
    assert len(_left(db)) == 1


# ------------------------------------- shipped hfdl_squitter rows nobody drains


def _shipped(days_ago: float):
    return ("sigmondb", "hfdl_squitter", _queued(days_ago), "hfdl-recorder", 0)


def test_stale_shipped_default_is_7_days():
    assert se.STALE_SHIPPED_DAYS == 7


def test_shipped_constants_match_the_writer():
    from hfdl_recorder.timing import batch
    assert (se.SHIPPED_DB, se.SHIPPED_TABLE) == (batch.SIGMONDB_MODE, batch.SQUITTER_TABLE)
    assert se.PRODUCER == batch.SIGMONDB_PRODUCER


def test_unsent_shipped_rows_past_7_days_go_when_the_feature_is_absent(tmp_path, caplog):
    """A row the uploader sent is gone already.  One still here past 7 days,
    on a station whose hs-uploader definitely lacks the feature, has no
    uploader that will ever send it."""
    db = _sink(tmp_path, [_shipped(30), _shipped(8), _shipped(6), _shipped(0)])
    with caplog.at_level("WARNING", logger=se.__name__):
        ans = _expire(db, days=30)
    assert ans["deleted"] == 0 and ans["stale_shipped_deleted"] == 2
    assert ans["complete"] is True and ans["refused"] is False
    assert [r[2] for r in _left(db)] == [_queued(6), _queued(0)]
    assert any("2" in m and "hfdl_squitter" in m for m in caplog.messages)


def test_stale_shipped_age_ignores_the_callers_days(tmp_path):
    db = _sink(tmp_path, [_shipped(10), _own(10)])
    ans = _expire(db, days=30)
    assert ans["deleted"] == 0 and ans["stale_shipped_deleted"] == 1
    assert _left(db) == [_own(10)]


def test_local_rows_unaffected_by_the_shipped_pass(tmp_path):
    db = _sink(tmp_path, [_own(10), _own(3), _shipped(10), _shipped(3)])
    ans = _expire(db, days=7)
    assert ans["deleted"] == 1 and ans["stale_shipped_deleted"] == 1
    assert _left(db) == [_own(3), _shipped(3)]


def test_the_shipped_pass_touches_only_our_unsent_squitter_rows(tmp_path):
    keep = [
        ("sigmondb", "hfdl_squitter", _queued(90), "someone-else", 0),
        ("sigmondb", "hfdl_squitter", _queued(90), "hfdl-recorder", 1),
        ("sigmondb", "arrival", _queued(90), "hfdl-recorder", 0),
        ("sigmondb", "capture", _queued(90), "hfdl-recorder", 0),
        ("sigmondb", "hfdl_probe", _queued(90), "hfdl-recorder", 0),
        ("sigmondb", "hfdl_squitter", "1 Jan 2020", "hfdl-recorder", 0),
    ]
    db = _sink(tmp_path, keep + [_shipped(90)])
    ans = _expire(db)
    assert ans["stale_shipped_deleted"] == 1
    assert _left(db) == keep


def test_no_stale_shipped_rows_log_nothing(tmp_path, caplog):
    db = _sink(tmp_path, [_shipped(1)])
    with caplog.at_level("WARNING", logger=se.__name__):
        ans = _expire(db)
    assert ans["stale_shipped_deleted"] == 0 and caplog.messages == []


@pytest.mark.parametrize("features,cause", [(PRESENT, ""), (None, "timed out after 60 s")],
                         ids=["feature-present", "unknown"])
def test_stale_shipped_rows_stay_unless_the_feature_is_definitely_absent(
        tmp_path, caplog, features, cause):
    """With the feature present, an old unsent row is held on purpose (hold
    or fill mode, a wd30 outage); with the answer unknown, no one can say.
    Either way the rows stay, and a WARNING gives their count and age."""
    db = _sink(tmp_path, [_shipped(12.5), _shipped(8), _shipped(1), _own(10)])
    with caplog.at_level("WARNING", logger=se.__name__):
        ans = _expire(db, days=7, features_probe=_probe(features, cause))
    assert ans["deleted"] == 1 and ans["stale_shipped_deleted"] == 0
    assert ans["stale_shipped_held"] == 2 and ans["complete"] is True
    assert _left(db) == [_shipped(12.5), _shipped(8), _shipped(1)]
    (msg,) = caplog.messages
    assert "2" in msg and "hfdl_squitter" in msg and "12.5 days" in msg
    if cause:
        assert cause in msg


def test_no_stale_shipped_rows_never_ask_hs_uploader(tmp_path):
    asked = []
    db = _sink(tmp_path, [_shipped(1), _own(40)])
    ans = _expire(db, features_probe=_probe(PRESENT, asked=asked))
    assert asked == [] and ans["deleted"] == 1 and ans["stale_shipped_held"] == 0


def test_the_shipped_pass_is_bounded_in_batches(tmp_path):
    db = _sink(tmp_path, [_shipped(40 + i) for i in range(10)])
    ans = _expire(db, batch_rows=3)
    assert ans["stale_shipped_deleted"] == 10 and ans["complete"] is True
    assert _left(db) == []


# ---------------------------------------------------------------- the CLI


def test_inventory_declares_the_sink_as_expiring():
    from hfdl_recorder.config import load_config
    from hfdl_recorder.contract import build_inventory
    fixture = Path(__file__).parent / "fixtures" / "test-config.toml"
    inv = build_inventory(load_config(fixture), fixture)
    for inst in inv["instances"]:
        sinks = [s for s in inst["data_sinks"] if s["target"] == TARGET]
        assert len(sinks) == 1
        s = sinks[0]
        assert s["kind"] == "service" and s["expires"] is True
        assert s["retention_days"] == se.RETENTION_DAYS


def test_cli_without_the_kit_exits_2(monkeypatch, capsys):
    """sigmond reads exit 2 as "verb not supported"."""
    from hfdl_recorder import cli
    monkeypatch.setattr(se, "load_kit", lambda: None)
    monkeypatch.setattr(sys, "argv", ["hfdl-recorder", "storage", "expire",
                                      "--target", TARGET, "--days", "30", "--json"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


SIGMOND_LIB = Path(__file__).resolve().parents[2] / "sigmond" / "lib"


@pytest.mark.skipif(not (SIGMOND_LIB / "sigmond" / "storage" / "client_kit.py").is_file(),
                    reason="sigmond checkout not beside this repo")
def test_cli_answers_sigmonds_call_with_the_real_kit(tmp_path, monkeypatch, capsys):
    """The exact argv sigmond's clientcall.call_expire builds."""
    from hfdl_recorder import cli
    monkeypatch.syspath_prepend(str(SIGMOND_LIB))
    for k in [k for k in sys.modules if k == "sigmond" or k.startswith("sigmond.")]:
        monkeypatch.delitem(sys.modules, k)
    now = datetime.now(timezone.utc)
    db = _sink(tmp_path, [
        ("hfdl", "squitter_timing", (now - timedelta(days=40)).isoformat(), "hfdl-recorder", 1),
        ("hfdl", "squitter_timing", (now - timedelta(days=1)).isoformat(), "hfdl-recorder", 1),
    ])
    monkeypatch.setenv("HAMSCI_SINK_PATH", str(db))
    monkeypatch.setattr(sys, "argv", [
        "hfdl-recorder", "storage", "expire", "--target", TARGET, "--days", "30",
        "--max-seconds", "60", "--json"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    ans = json.loads(capsys.readouterr().out)
    assert ans["deleted"] == 1 and ans["complete"] is True and ans["refused"] is False
    assert len(_left(db)) == 1
